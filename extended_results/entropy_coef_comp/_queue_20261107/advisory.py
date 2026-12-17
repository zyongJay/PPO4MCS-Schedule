"""User-authorized finite replay drift becomes diagnostic; PPO arithmetic is unchanged."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch


def make_verifier(native, audit_path, continuation_id):
    @torch.no_grad()
    def verify(agent, buffer, chunk, raw_error, update_index):
        if not np.isfinite(raw_error):
            raise FloatingPointError('Nonfinite replay error')
        if any(isinstance(m, (torch.nn.Dropout, torch.nn.modules.batchnorm._BatchNorm))
               for m in agent.actor.modules()):
            raise RuntimeError('Replay diagnostic requires deterministic Actor modules')
        groups = defaultdict(list)
        for index, row in enumerate(buffer.rows):
            groups[row['graph_id']].append(index)
        affected = {}; verification_error = 0.
        for start in range(0, len(buffer), chunk):
            ids = list(range(start, min(start+chunk, len(buffer))))
            batch = buffer.batch(ids, agent.device)
            logits, _ = agent.actor(batch['states'], batch['candidates'], batch['context'])
            logs = agent.distribution(logits, batch['mask']).log_prob(batch['action'])
            errors = (logs-batch['old_log_prob']).abs()
            if not torch.isfinite(errors).all():
                raise FloatingPointError('Nonfinite numeric replay verification')
            verification_error = max(verification_error, errors.max().item())
            for offset in (errors > native.STRICT_TOLERANCE).nonzero().flatten().cpu().tolist():
                affected[ids[offset]] = logits[offset].detach().clone()
        by_graph = defaultdict(list)
        for index in affected:
            by_graph[buffer.rows[index]['graph_id']].append(index)
        max_original, max_probability, max_kl = 0., 0., 0.
        for graph_id, indexes in by_graph.items():
            ids = groups[graph_id]
            original = buffer.batch(ids, agent.device)
            logits, _ = agent.actor(original['states'], original['candidates'], original['context'])
            logs = agent.distribution(logits, original['mask']).log_prob(original['action'])
            errors = (logs-original['old_log_prob']).abs()
            if not torch.isfinite(errors).all():
                raise FloatingPointError('Nonfinite original-group replay')
            max_original = max(max_original, errors.max().item())
            locations = {index:offset for offset, index in enumerate(ids)}
            for index in indexes:
                offset = locations[index]; mask = original['mask'][offset]
                reference = logits[offset][mask].double().log_softmax(-1)
                batched = affected[index][mask].double().log_softmax(-1)
                probability = (reference.exp()-batched.exp()).abs().max().item()
                kl = max(0., (reference.exp()*(reference-batched)).sum().item())
                if not np.isfinite(probability+kl):
                    raise FloatingPointError('Nonfinite probability/KL replay diagnostic')
                max_probability = max(max_probability, probability); max_kl = max(max_kl, kl)
        violations = dict(raw_ceiling=raw_error > native.NUMERIC_CEILING,
                          verification_ceiling=verification_error > native.NUMERIC_CEILING,
                          original_group=max_original > native.STRICT_TOLERANCE,
                          probability=max_probability > native.PROBABILITY_TOLERANCE,
                          kl=max_kl > native.KL_TOLERANCE)
        result = dict(continuation_id=continuation_id, enforcement='advisory_user_requested',
                      update_index=update_index, raw_replay_error=raw_error,
                      strict_tolerance=native.STRICT_TOLERANCE, numeric_ceiling=native.NUMERIC_CEILING,
                      probability_tolerance=native.PROBABILITY_TOLERANCE, kl_tolerance=native.KL_TOLERANCE,
                      verification_replay_error=verification_error, affected_samples=len(affected),
                      checked_rollout_groups=len(by_graph), original_group_replay_error=max_original,
                      max_probability_difference=max_probability, max_kl=max_kl,
                      first_episode=min(r['episode'] for r in buffer.rows),
                      last_episode=max(r['episode'] for r in buffer.rows), violations=violations,
                      accepted=not any(violations.values()), continued_by_user_request=True)
        destinations = {Path(audit_path)}
        if native.AUDIT_PATH is not None:
            destinations.add(Path(native.AUDIT_PATH))
        for path in destinations:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a') as stream:
                stream.write(json.dumps(result, allow_nan=False)+'\n')
        print('NUMERIC_REPLAY_ADVISORY '+json.dumps(result, allow_nan=False), flush=True)
        return result
    return verify
