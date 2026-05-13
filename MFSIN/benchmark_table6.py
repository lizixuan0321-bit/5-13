#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Table 6 style static metrics for MSFIN (Params, FLOPs, Mem).

Time (S): run training with:  python train.py ... -log_epoch_time
          (mean train-only wall time for epochs 2–6).

Dependencies:  pip install fvcore
Run from this directory:  cd MFSIN && python benchmark_table6.py -dataset cub -no_wandb
"""

import sys

import torch
import torch.nn as nn

from common.utils import setup_run, set_seed_table6_profile, unwrap_model
from models.msfin import MSFIN


def local_shape(sele_local_shot, sele_local_query, args):
    _, c, n = sele_local_shot.shape
    sele_local_shot = sele_local_shot.reshape(args.way, -1, c, n)
    sele_local_shot = sele_local_shot.permute(0, 2, 1, 3).reshape(args.way, c, -1)

    sele_local_query = sele_local_query.reshape(args.way * args.query, -1, c, n)
    sele_local_query = sele_local_query.permute(0, 2, 1, 3).reshape(args.way * args.query, c, -1)

    return sele_local_shot, sele_local_query


class HeadWrapper(nn.Module):
    """
    Head only (no encoder): same forward path as train.py from local_feat1 through mfin.
    Input feat1/feat2 are full-episode encoder outputs (B, 320, 10, 10) and (B, 640, 5, 5).
    """

    def __init__(self, msfin: MSFIN, args):
        super().__init__()
        self.msfin = msfin
        self.args = args

    def forward(self, feat1, feat2):
        m = self.msfin
        args = self.args
        k = args.way * args.shot
        m.train()

        data_shot1, data_query1 = feat1[:k], feat1[k:]
        data_shot2, data_query2 = feat2[:k], feat2[k:]

        if args.shot > 1:
            data_shot1 = data_shot1.view(args.shot, args.way, *data_shot1.shape[1:])
            data_shot2 = data_shot2.view(args.shot, args.way, *data_shot2.shape[1:])
            data_shot1 = data_shot1.mean(dim=0)
            data_shot2 = data_shot2.mean(dim=0)

        m.mode = 'local_feat1'
        local_shot1 = m(data_shot1)
        local_query1 = m(data_query1)

        m.mode = 'local_feat2'
        local_shot2 = m(data_shot2)
        local_query2 = m(data_query2)

        m.mode = 'msfn1'
        glo_shot1 = m(data_shot1)
        glo_query1 = m(data_query1)
        sele_local_shot1 = m(local_shot1)
        sele_local_query1 = m(local_query1)
        sele_local_shot1, sele_local_query1 = local_shape(sele_local_shot1, sele_local_query1, args)

        m.mode = 'msfn2'
        glo_shot2 = m(data_shot2)
        glo_query2 = m(data_query2)
        sele_local_shot2 = m(local_shot2)
        sele_local_query2 = m(local_query2)
        sele_local_shot2, sele_local_query2 = local_shape(sele_local_shot2, sele_local_query2, args)

        m.mode = 'mfin'
        all_shot = torch.cat((glo_shot1, glo_shot2, sele_local_shot1, sele_local_shot2), dim=-1)
        all_qry = torch.cat((glo_query1, glo_query2, sele_local_query1, sele_local_query2), dim=-1)
        logits, absolute_logits = m((all_shot, all_qry))
        return logits + absolute_logits.mean() * 0.0


def run_eval_episode_once(model, data, args):
    """Single eval-style episode forward (encoder -> logits), matches test.evaluate body."""
    model.eval()
    k = args.way * args.shot
    core = unwrap_model(model)
    core.mode = 'encoder'
    data1, data2 = model(data)
    data_shot1, data_query1 = data1[:k], data1[k:]
    data_shot2, data_query2 = data2[:k], data2[k:]

    if args.shot > 1:
        data_shot1 = data_shot1.view(args.shot, args.way, *data_shot1.shape[1:])
        data_shot2 = data_shot2.view(args.shot, args.way, *data_shot2.shape[1:])
        data_shot1 = data_shot1.mean(dim=0)
        data_shot2 = data_shot2.mean(dim=0)

    core.mode = 'local_feat1'
    local_shot1 = model(data_shot1)
    local_query1 = model(data_query1)

    core.mode = 'local_feat2'
    local_shot2 = model(data_shot2)
    local_query2 = model(data_query2)

    core.mode = 'msfn1'
    glo_shot1 = model(data_shot1)
    glo_query1 = model(data_query1)
    sele_local_shot1 = model(local_shot1)
    sele_local_query1 = model(local_query1)
    sele_local_shot1, sele_local_query1 = local_shape(sele_local_shot1, sele_local_query1, args)

    core.mode = 'msfn2'
    glo_shot2 = model(data_shot2)
    glo_query2 = model(data_query2)
    sele_local_shot2 = model(local_shot2)
    sele_local_query2 = model(local_query2)
    sele_local_shot2, sele_local_query2 = local_shape(sele_local_shot2, sele_local_query2, args)

    core.mode = 'mfin'
    all_shot = torch.cat((glo_shot1, glo_shot2, sele_local_shot1, sele_local_shot2), dim=-1)
    all_qry = torch.cat((glo_query1, glo_query2, sele_local_query1, sele_local_query2), dim=-1)
    return model((all_shot, all_qry))


def main():
    if not torch.cuda.is_available():
        print('CUDA required for this benchmark.', file=sys.stderr)
        sys.exit(1)

    if not any(a == '-no_wandb' for a in sys.argv):
        sys.argv.append('-no_wandb')

    args = setup_run(arg_mode='train')
    set_seed_table6_profile()

    b = args.way * (args.shot + args.query)
    if b != 80 or args.way != 5 or args.shot != 1 or args.query != 15:
        print(
            f'[warn] Table6 protocol expects 5-way 1-shot 15-query (B=80); got way={args.way} shot={args.shot} query={args.query} (B={b}).',
            file=sys.stderr,
        )

    dev = torch.device('cuda:0')
    model = MSFIN(args).cuda()

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'Params(M): {params_m:.2f}')

    try:
        from fvcore.nn import FlopCountAnalysis
    except ImportError:
        print('fvcore not installed. Run: pip install fvcore', file=sys.stderr)
        sys.exit(1)

    feat1 = torch.randn(b, 320, 10, 10, device=dev, dtype=torch.float32)
    feat2 = torch.randn(b, 640, 5, 5, device=dev, dtype=torch.float32)
    wrapper = HeadWrapper(model, args).cuda()
    flops_analyzer = FlopCountAnalysis(wrapper, (feat1, feat2))
    flops_g = flops_analyzer.total() / 1e9
    print(f'Flops(G): {flops_g:.3f}')

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    model.eval()
    data = torch.randn(b, 3, 84, 84, device=dev, dtype=torch.float32)
    with torch.no_grad():
        _ = run_eval_episode_once(model, data, args)
    torch.cuda.synchronize(dev)
    mem_g = torch.cuda.max_memory_allocated(dev) / 1e9
    print(f'Mem(G): {mem_g:.2f}')

    print('Time(S): train with -log_epoch_time (mean of epochs 2–6, train-only).')


if __name__ == '__main__':
    main()
