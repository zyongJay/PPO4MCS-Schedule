"""Additional3D surfaces for two saved legacy-detour factorial experiments."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
METRIC = 'legacy_avg_ev_detour_distance_km'
SPECS = {
    'electricity': dict(x='mean',y='std',xlabel='Average residual electricity of EVs (kWh)',
        ylabel='Standard deviation of EV electricity (kWh)',stem='ev_detour_distance_vs_mean_electricity_3d_legacy',
        azimuth=45),
    'scale': dict(x='ev',y='mcs',xlabel='Number of EVs',ylabel='Number of MCSs',
        stem='ev_detour_distance_vs_evs_3d_legacy',azimuth=-135),
}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def render(group,spec):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize,LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator,FormatStrFormatter
    directory = HERE/group
    source,manifest_path = directory/'summary.csv',directory/'manifest.json'
    protected = {p.name:sha(p) for p in directory.iterdir()
                 if p.is_file() and p.name not in (spec['stem']+'.png',spec['stem']+'.svg',
                                                   'surface_points_legacy.csv','surface_3d_manifest.json')}
    with source.open(newline='') as stream: rows=list(csv.DictReader(stream))
    manifest = json.loads(manifest_path.read_text())
    xs = sorted({int(r[spec['x']]) for r in rows})
    ys = sorted({int(r[spec['y']]) for r in rows})
    if len(rows)!=len(xs)*len(ys): raise ValueError('Incomplete factorial grid')
    points={}
    for row in rows:
        if row['model']!='XORSGAT' or int(row['scenarios'])!=100 or int(row['valid_scenarios'])!=100:
            raise ValueError('Unexpected scene protocol')
        pair=(int(row[spec['x']]),int(row[spec['y']]))
        if pair in points: raise ValueError('Duplicate surface coordinate')
        z=float(row[METRIC])
        if not math.isfinite(z): raise ValueError('Undefined surface height')
        points[pair]=z
    # Verify these heights are exactly the existing line-chart values.
    for y in ys:
        if [points[x,y] for x in xs]!=manifest['values'][str(y)]:
            raise ValueError('Surface differs from saved line plot')
    X,Y=np.meshgrid(xs,ys)
    Z=np.asarray([[points[x,y] for x in xs] for y in ys],dtype=float)
    # Refine only the displayed mesh using piecewise bilinear interpolation;
    # original observations/CSV remain exactly the25 or35 measured means.
    fine_x=np.linspace(min(xs),max(xs),(len(xs)-1)*16+1)
    fine_y=np.linspace(min(ys),max(ys),(len(ys)-1)*16+1)
    along_x=np.asarray([np.interp(fine_x,xs,row) for row in Z])
    fine_z=np.column_stack([np.interp(fine_y,ys,along_x[:,i]) for i in range(len(fine_x))])
    fine_X,fine_Y=np.meshgrid(fine_x,fine_y)
    palette=['#8000ff','#004bff','#00d9ff','#20ed58','#fff000','#ff0000']
    cmap=LinearSegmentedColormap.from_list('low_purple_high_red',palette,N=256)
    with plt.rc_context({'font.family':'DejaVu Serif','font.size':11,
                         'figure.facecolor':'white','axes.facecolor':'white'}):
        fig=plt.figure(figsize=(10.2,8.1))
        ax=fig.add_subplot(111,projection='3d')
        ax.plot_surface(fine_X,fine_Y,fine_z,cmap=cmap,norm=Normalize(vmin=float(Z.min()),vmax=float(Z.max())),
            rstride=1,cstride=1,edgecolor='none',linewidth=0,
            antialiased=True,shade=False,alpha=1.)
        ax.plot_wireframe(X,Y,Z,color=(.28,.28,.28,.35),linewidth=.55,rstride=1,cstride=1)
        # Iso-height lines lie on the actual surface, not on a fictitious floor.
        levels=np.linspace(float(Z.min()),float(Z.max()),11)[1:-1]
        ax.contour(fine_X,fine_Y,fine_z,levels=levels,colors='#555555',linewidths=.45,alpha=.5)
        ax.set_xlabel(spec['xlabel'],labelpad=13)
        ax.set_ylabel(spec['ylabel'],labelpad=14)
        ax.set_zlabel('Average detour distance of EVs (km)',labelpad=13)
        ax.set_xticks(xs);ax.set_yticks(ys)
        # Restore the original rising-face presentation, before subsequent
        # axis-reversal and requested relative-angle experiments.
        ax.set_xlim(min(xs),max(xs));ax.set_ylim(max(ys),min(ys))
        span=float(Z.max()-Z.min());pad=max(.02,span*.07)
        ax.set_zlim(float(Z.min())-pad,float(Z.max())+pad)
        ax.zaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.zaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.tick_params(axis='both',labelsize=9,pad=3)
        ax.tick_params(axis='y',pad=6)
        # Each surface keeps its original camera facing the rising slope.
        ax.view_init(elev=28,azim=spec['azimuth'])
        ax.set_box_aspect((1.25,1.,.95))
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.pane.set_facecolor((1,1,1,1))
            axis.pane.set_edgecolor('#b7b7b7')
            axis._axinfo['grid'].update(color=(.75,.75,.75,.35),linewidth=.6)
        fig.subplots_adjust(left=.05,right=.93,bottom=.08,top=.98)
        files={}
        for ext in ('png','svg'):
            path=directory/(spec['stem']+'.'+ext)
            fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.35)
            files[path.name]=sha(path)
        plt.close(fig)
    data=directory/'surface_points_legacy.csv'
    with data.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=[spec['x'],spec['y'],METRIC])
        writer.writeheader()
        writer.writerows({spec['x']:x,spec['y']:y,METRIC:points[x,y]} for y in ys for x in xs)
    if any(sha(directory/name)!=digest for name,digest in protected.items()):
        raise ValueError('Existing line figures or data changed')
    write_json(directory/'surface_3d_manifest.json',dict(group=group,plot_type='3d_surface',
        x_field=spec['x'],y_field=spec['y'],z_field=METRIC,x_values=xs,y_values=ys,
        z_grid=Z.tolist(),z_min=float(Z.min()),z_max=float(Z.max()),
        original_grid_points=len(rows),scenarios_per_point=100,colormap='low_purple_high_red',
        colors_low_to_high=palette,camera_elevation=28,camera_azimuth=spec['azimuth'],
        x_axis_limits=[min(xs),max(xs)],y_axis_limits=[max(ys),min(ys)],
        view='restored original rising-face-toward-viewer presentation',
        surface='bilinear interpolation only for displaying the mesh; no extrapolation or additional test observations',
        formula=manifest['formula'],legacy_bias_warning=manifest['warning'],
        source_sha256=protected,files=files,grid_csv_sha256=sha(data),
        plotting_source_sha256=sha(__file__),original_line_charts_unchanged=True,no_new_simulation=True))
    print('LEGACY_3D_COMPLETE '+group+' '+str(Z.shape),flush=True)


def main():
    os.environ.setdefault('MPLCONFIGDIR',str(HERE/'_matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    for group,spec in SPECS.items():render(group,spec)


if __name__=='__main__':main()
