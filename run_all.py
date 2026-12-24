import argparse
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPERIMENTS = {
    'exp01': ('synthetic', 'experiments.exp01_motivating_obs'),
    'exp02': ('synthetic', 'experiments.exp02_soft_order'),
    'exp03': ('synthetic', 'experiments.exp03_sharp_discontinuous'),
    'exp04': ('synthetic', 'experiments.exp04_order_selection'),
    'exp05': ('synthetic', 'experiments.exp05_kernel_comparison'),
    'exp06': ('synthetic', 'experiments.exp06_kan_benchmarks'),
    'exp06b': ('synthetic', 'experiments.exp06b_kan_symmetric_budget'),
    'exp07': ('synthetic', 'experiments.exp07_2d_extension'),
    'exp08': ('synthetic', 'experiments.exp08_ablation'),
    'exp09': ('synthetic', 'experiments.exp09_exact_derivatives'),
    'exp10': ('fmri', 'experiments.exp10_fmri_reconstruction'),
    'exp10b': ('fmri', 'experiments.exp10b_fmri_tuned_lr'),
    'exp11': ('fmri', 'experiments.exp11_latent_excursions'),
    'exp12': ('fmri', 'experiments.exp12_scene_validation'),
    'exp12b': ('fmri', 'experiments.exp12b_hrf_validation'),
    'exp13': ('fmri', 'experiments.exp13_conn_single_subject'),
    'exp14': ('fmri', 'experiments.exp14_conn_group'),
    'exp15': ('fmri', 'experiments.exp15_region_maps'),
    'exp16': ('fmri', 'experiments.exp16_robustness'),
    'exp17': ('analysis', 'experiments.exp17_learned_order_t3'),
    'exp18': ('analysis', 'experiments.exp18_isolate_nu'),
    'exp19': ('analysis', 'experiments.exp19_boundary_jumps'),
    'exp20': ('analysis', 'experiments.exp20_fmri_holdout'),
    'exp21': ('analysis', 'experiments.exp21_val_wd_control'),
    'exp21b': ('analysis', 'experiments.exp21b_val_wd_complete'),
    'exp22': ('analysis', 'experiments.exp22_connectivity_signs'),
    'exp23': ('analysis', 'experiments.exp23_compute_costs'),
}


def resolve_targets(suite, exp_names):
    if exp_names:
        targets = []
        for name in exp_names:
            key = name.strip()
            if key in EXPERIMENTS:
                targets.append((key, EXPERIMENTS[key][1]))
                continue
            matched = [(k, v[1]) for k, v in EXPERIMENTS.items() if v[1].endswith(key) or k == key]
            if not matched:
                raise ValueError(f'Unknown experiment: {name}')
            targets.extend(matched)
        return targets
    if suite == 'all':
        return [(k, v[1]) for k, v in EXPERIMENTS.items()]
    return [(k, v[1]) for k, v in EXPERIMENTS.items() if v[0] == suite]


def run_module(module_name):
    prev_argv = sys.argv[:]
    try:
        sys.argv = [module_name]
        runpy.run_module(module_name, run_name='__main__', alter_sys=True)
    finally:
        sys.argv = prev_argv


def main():
    parser = argparse.ArgumentParser(prog='run_all.py')
    parser.add_argument('--suite', choices=['synthetic', 'fmri', 'analysis', 'all'], default='all')
    parser.add_argument('--exp', nargs='+', default=None)
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()

    if args.list:
        for key, (suite, mod) in EXPERIMENTS.items():
            print(f'{key:8s} [{suite:9s}] {mod}')
        return

    targets = resolve_targets(args.suite, args.exp)
    t_start = time.time()
    for key, mod in targets:
        print(f'=== Running {key}: {mod} ===')
        t0 = time.time()
        run_module(mod)
        print(f'=== Finished {key} in {time.time() - t0:.2f}s ===')
    print(f'All {len(targets)} experiment(s) finished in {time.time() - t_start:.2f}s')


if __name__ == '__main__':
    main()
