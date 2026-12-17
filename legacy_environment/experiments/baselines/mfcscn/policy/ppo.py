"""Use the existing per-MCS pure MAPPO update without any auxiliary losses."""
from .. import bootstrap
from po_ppo import update, require_ppo_only
