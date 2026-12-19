import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.stats as stats
from astropy.table import Table
import arviz as az
import yaml
import os
import argparse
import warnings

"""
Diagnostics of the quality of a fitted Stan mixture model (run with
MixtureModel*.py), using the samples file written there
(<results_folder>/Chains/<outfile_stem>_samples.csv).  Needs the model to
write the pointwise log-likelihood (log_lik[n]) and posterior predictive
draws (x_tilde[n]) in its generated quantities block.

Reports (printed, and written to <results_folder>/Outputs/):
  1. Sampler health: divergences, max tree depth hits, E-BFMI per chain,
     R_hat and effective sample sizes of all scalar parameters.
  2. Information criteria:
       AIC, AICc, BIC   from the maximum log-likelihood over the posterior
                        draws (approximates the maximum likelihood; k = number
                        of scalar parameters, N = number of galaxies)
       DIC              Gelman et al. (2004) form, p_D = var(deviance)/2
       WAIC, PSIS-LOO   (arviz) as elpd and on the deviance scale (-2 elpd,
                        directly comparable with AIC/BIC), effective number of
                        parameters, and Pareto k diagnostics for LOO.
     Lower AIC/BIC/DIC/WAIC/LOOIC is better.  Differences only mean
     something between models fitted to the SAME galaxies.
  3. Posterior predictive checks:
       PIT values u_n = P(x_rep < lambda_n), which are uniform for a
       calibrated model (KS test overall and in age and mass bins);
       test statistics of the lambda_R distribution (mean, sd, fractions at
       low and high lambda_R, ...) with posterior predictive p-values;
       the lambda_R histogram against the predictive 90% band.
  Plots: <outfile_stem>_diagnostics.png and <outfile_stem>_traces.png.

With more than one config file, also compares the models with PSIS-LOO
(az.compare) and writes a table of all the criteria.

usage: python model_diagnostics.py config1.yaml [config2.yaml ...]
"""

parser = argparse.ArgumentParser(description='Diagnostics of fitted Stan mixture models')
parser.add_argument('config_filenames', nargs='+', help='config file(s) used for the fit(s)')
parser.add_argument('--compare_out', default=None, help='csv file for the model comparison table (if >1 config)')
args = parser.parse_args()


def load_run(config_filename):
    """Read the config, the data (with the same mask) and the samples."""
    with open(config_filename, 'r') as f:
        config = yaml.safe_load(f)

    if config['subsample']:
        data_df = pd.read_csv(f"{config['results_folder']}/Outputs/subsample.csv")
    else:
        table_data = Table.read(config['data_filename'], format='fits')
        data_df = table_data.to_pandas()
        data_df = data_df[eval(config['mask'])]
    lam = data_df[config['lambda_r_column_name']].values
    log_m = data_df[config['mass_column_name']].values
    age = 10**(data_df[config['age_column_name']].values-9.0) if 'age_column_name' in config else None
    N = len(lam)

    sfile = f"{config['results_folder']}/Chains/{config['outfile_stem']}_samples.csv"
    head = pd.read_csv(sfile, nrows=0).columns
    sampler = [c for c in head if c.endswith('__')]
    scalar = [c for c in head if ('[' not in c) and (not c.endswith('__')) and (not c.startswith('Unnamed'))]
    ll_cols = [f'log_lik[{i+1}]' for i in range(N)]
    xt_cols = [f'x_tilde[{i+1}]' for i in range(N)]
    for c in (ll_cols[0], xt_cols[0]):
        if c not in head:
            raise ValueError(f'{sfile} has no {c}: the model must write log_lik and x_tilde')
    s = pd.read_csv(sfile, usecols=sampler+scalar+ll_cols+xt_cols)
    params = [c for c in scalar if c != 'lp__']
    LL = s[ll_cols].values
    if not np.all(np.isfinite(LL)):
        raise ValueError('log_lik contains non-finite values: is it assigned in generated quantities?')
    return dict(config=config, name=config['outfile_stem'], lam=lam, log_m=log_m, age=age, N=N,
                s=s, params=params, LL=LL, XT=s[xt_cols].values)


def sampler_health(r):
    s = r['s']
    out = {}
    chains = s['chain__'].values.astype(int)
    out['n_draws'] = len(s)
    out['n_chains'] = len(np.unique(chains))
    out['divergences'] = int(s['divergent__'].sum())
    out['treedepth_hits'] = int((s['treedepth__'] >= 10).sum())
    ebfmi = []
    for c in np.unique(chains):
        e = s.loc[chains == c, 'energy__'].values
        ebfmi.append(np.sum(np.diff(e)**2)/np.sum((e-e.mean())**2))
    out['ebfmi_min'] = float(np.min(ebfmi))
    # R_hat and ESS of the scalar parameters, per chain:
    nc = out['n_chains']
    post = {p: np.array([s.loc[chains == c, p].values for c in np.unique(chains)]) for p in r['params']}
    ds = az.convert_to_dataset(post)
    tab = pd.DataFrame({'mean': [post[p].mean() for p in r['params']],
                        'sd': [post[p].std() for p in r['params']],
                        'R_hat': az.rhat(ds).to_pandas()[r['params']].values,
                        'ESS_bulk': az.ess(ds, method='bulk').to_pandas()[r['params']].values,
                        'ESS_tail': az.ess(ds, method='tail').to_pandas()[r['params']].values},
                       index=r['params'])
    out['rhat_max'] = float(tab.R_hat.max())
    out['ess_bulk_min'] = float(tab.ESS_bulk.min())
    out['ess_tail_min'] = float(tab.ESS_tail.min())
    return out, tab, post


def info_criteria(r, post):
    LL = r['LL']
    N = r['N']
    k = len(r['params'])
    lnL = LL.sum(axis=1)
    lnL_max = lnL.max()
    out = dict(N=N, k=k, lnL_max=lnL_max, lnL_mean=lnL.mean())
    out['AIC'] = 2*k - 2*lnL_max
    out['AICc'] = out['AIC'] + 2*k*(k+1)/(N-k-1)
    out['BIC'] = k*np.log(N) - 2*lnL_max
    dev = -2*lnL
    out['p_DIC'] = 0.5*dev.var()
    out['DIC'] = dev.mean() + out['p_DIC']
    chains = r['s']['chain__'].values.astype(int)
    nc = len(np.unique(chains))
    ll3 = np.array([LL[chains == c] for c in np.unique(chains)])      # (chain, draw, N)
    idata = az.from_dict(posterior=post, log_likelihood={'lambda_r': ll3})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        w = az.waic(idata, pointwise=True)
        l = az.loo(idata, pointwise=True)
    out['elpd_waic'] = w.elpd_waic; out['se_waic'] = w.se; out['p_waic'] = w.p_waic
    out['WAIC'] = -2*w.elpd_waic
    out['elpd_loo'] = l.elpd_loo; out['se_loo'] = l.se; out['p_loo'] = l.p_loo
    out['LOOIC'] = -2*l.elpd_loo
    kh = np.asarray(l.pareto_k)
    out['pareto_k_gt0.7'] = int((kh > 0.7).sum())
    out['pareto_k_gt1'] = int((kh > 1.0).sum())
    return out, idata, np.asarray(l.loo_i), kh


def ppc(r):
    lam, XT = r['lam'], r['XT']
    pit = (XT < lam[None, :]).mean(axis=0)
    out = {}
    out['PIT_KS_D'], out['PIT_KS_p'] = stats.kstest(pit, 'uniform')
    out['PIT_frac_lt0.025'] = float((pit < 0.025).mean())
    out['PIT_frac_gt0.975'] = float((pit > 0.975).mean())
    # test statistics, observed vs replicated:
    tests = {'mean': np.mean, 'sd': np.std,
             'skewness': lambda x: stats.skew(x),
             'frac < 0.15': lambda x: np.mean(x < 0.15),
             'frac 0.15-0.30': lambda x: np.mean((x >= 0.15) & (x < 0.30)),
             'frac > 0.70': lambda x: np.mean(x > 0.70),
             'max': np.max,
             '99th pct': lambda x: np.percentile(x, 99)}
    tt = []
    for name, f in tests.items():
        obs = f(lam)
        rep = np.array([f(x) for x in XT])
        tt.append(dict(stat=name, observed=obs, rep_median=np.median(rep),
                       rep_lo=np.percentile(rep, 5), rep_hi=np.percentile(rep, 95),
                       p_value=np.mean(rep >= obs), rep=rep))
    return out, pit, tt


def pit_bins(x, pit, edges):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() < 10:
            continue
        rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), mean_PIT=pit[m].mean(),
                         KS_p=stats.kstest(pit[m], 'uniform').pvalue,
                         frac_tails=np.mean((pit[m] < 0.05) | (pit[m] > 0.95))))
    return pd.DataFrame(rows)


def make_plots(r, ic, loo_i, kh, pit, tt, tab_age, tab_mass, post):
    cfg = r['config']
    lam, age, log_m = r['lam'], r['age'], r['log_m']
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 4)

    # PIT histogram:
    ax = fig.add_subplot(gs[0, 0])
    ax.hist(pit, bins=20, range=(0, 1), color='0.7', edgecolor='k')
    n = len(pit); e = n/20
    ax.axhline(e, color='firebrick'); ax.axhspan(e-2*np.sqrt(e), e+2*np.sqrt(e), color='firebrick', alpha=0.15)
    ax.set_xlabel(r'PIT  $P(\lambda_{rep} < \lambda_{obs})$'); ax.set_ylabel('N')
    ax.set_title(f"PIT (uniform if calibrated): KS p = {stats.kstest(pit,'uniform').pvalue:.2g}", fontsize=9)

    # PIT by age and mass:
    for j, (tab, lab) in enumerate([(tab_age, 'age (Gyr)'), (tab_mass, r'log M$_*$')]):
        ax = fig.add_subplot(gs[0, 1+j])
        if len(tab):
            xc = 0.5*(tab.lo+tab.hi)
            ax.errorbar(xc, tab.mean_PIT, yerr=np.sqrt(1/12/tab.n), fmt='o-', color='k', label='mean PIT')
            ax.plot(xc, tab.frac_tails, 's--', color='tab:blue', label='frac PIT<0.05 or >0.95')
            ax.axhline(0.5, color='k', ls=':'); ax.axhline(0.1, color='tab:blue', ls=':')
            for x_, p_ in zip(xc, tab.KS_p):
                ax.text(x_, 0.92, f'{p_:.2g}', ha='center', fontsize=7, color='firebrick' if p_ < 0.01 else 'k')
        ax.set_ylim(0, 1); ax.set_xlabel(lab)
        ax.set_title('PIT by bin (numbers: KS p; red < 0.01)', fontsize=9)
        ax.legend(fontsize=7, loc='lower left')

    # lambda histogram with predictive band:
    ax = fig.add_subplot(gs[0, 3])
    bins = np.linspace(0, 1, 41)
    h_obs = np.histogram(lam, bins)[0]
    h_rep = np.array([np.histogram(x, bins)[0] for x in r['XT'][::max(1, len(r['XT'])//1000)]])
    xc = 0.5*(bins[1:]+bins[:-1])
    ax.fill_between(xc, np.percentile(h_rep, 5, axis=0), np.percentile(h_rep, 95, axis=0), step='mid', color='orange', alpha=0.4, label='predictive 90%')
    ax.step(xc, np.median(h_rep, axis=0), where='mid', color='orange')
    ax.step(xc, h_obs, where='mid', color='k', label='data')
    ax.set_xlabel(r'$\lambda_R$'); ax.set_ylabel('N'); ax.legend(fontsize=8)
    ax.set_title('posterior predictive distribution', fontsize=9)

    # test statistics:
    sub = gs[1, :].subgridspec(1, len(tt))
    for j, t in enumerate(tt):
        ax = fig.add_subplot(sub[j])
        ax.hist(t['rep'], bins=30, color='orange', alpha=0.7)
        ax.axvline(t['observed'], color='k', lw=2)
        ax.set_title(f"{t['stat']}\np = {t['p_value']:.2f}", fontsize=8)
        ax.tick_params(labelsize=7); ax.set_yticks([])

    # pointwise LOO and Pareto k:
    ax = fig.add_subplot(gs[2, 0:2])
    c = age if age is not None else log_m
    sc = ax.scatter(lam, loo_i, c=c, s=6, cmap='plasma')
    plt.colorbar(sc, ax=ax, label='age (Gyr)' if age is not None else r'log M$_*$')
    ax.set_xlabel(r'$\lambda_R$'); ax.set_ylabel(r'pointwise elpd$_{loo}$')
    ax.set_title('pointwise predictive accuracy (low = poorly predicted galaxies)', fontsize=9)
    ax = fig.add_subplot(gs[2, 2])
    ax.scatter(lam, kh, s=6, c='k')
    ax.axhline(0.7, color='firebrick', ls='--')
    ax.set_xlabel(r'$\lambda_R$'); ax.set_ylabel(r'Pareto $\hat{k}$')
    ax.set_title(f"PSIS-LOO reliability: {int((kh>0.7).sum())} with k > 0.7", fontsize=9)

    # summary text:
    ax = fig.add_subplot(gs[2, 3]); ax.axis('off')
    txt = [f"{r['name']}", f"N = {ic['N']}, k = {ic['k']}", "",
           f"ln L_max   {ic['lnL_max']:.1f}",
           f"AIC        {ic['AIC']:.1f}", f"AICc       {ic['AICc']:.1f}", f"BIC        {ic['BIC']:.1f}",
           f"DIC        {ic['DIC']:.1f}  (p_D {ic['p_DIC']:.1f})",
           f"WAIC       {ic['WAIC']:.1f}  (p {ic['p_waic']:.1f})",
           f"LOOIC      {ic['LOOIC']:.1f} +- {2*ic['se_loo']:.1f}  (p {ic['p_loo']:.1f})",
           f"elpd_loo   {ic['elpd_loo']:.1f} +- {ic['se_loo']:.1f}"]
    ax.text(0, 1, '\n'.join(txt), va='top', family='monospace', fontsize=9, transform=ax.transAxes)
    fig.suptitle(f"Model diagnostics: {r['name']}")
    fig.tight_layout()
    fn = f"{cfg['results_folder']}/Plots/{cfg['outfile_stem']}_diagnostics"
    fig.savefig(fn+'.png', dpi=120); fig.savefig(fn+'.pdf')
    plt.close(fig)

    # traces and posteriors of the scalar parameters:
    p = list(post)
    fig, axs = plt.subplots(len(p), 2, figsize=(11, 1.3*len(p)), gridspec_kw=dict(width_ratios=[3, 1]))
    for i, q in enumerate(p):
        for ch in post[q]:
            axs[i, 0].plot(ch, lw=0.3, alpha=0.7)
            axs[i, 1].hist(ch, bins=40, histtype='step', density=True)
        axs[i, 0].set_ylabel(q, fontsize=8, rotation=0, ha='right'); axs[i, 0].tick_params(labelsize=6)
        axs[i, 1].set_yticks([]); axs[i, 1].tick_params(labelsize=6)
    axs[-1, 0].set_xlabel('draw')
    fig.tight_layout()
    fig.savefig(f"{cfg['results_folder']}/Plots/{cfg['outfile_stem']}_traces.png", dpi=110)
    plt.close(fig)


results = []
loos = {}
for cf in args.config_filenames:
    r = load_run(cf)
    cfg = r['config']
    os.makedirs(f"{cfg['results_folder']}/Outputs", exist_ok=True)
    os.makedirs(f"{cfg['results_folder']}/Plots", exist_ok=True)
    print(f"\n=== {r['name']}  ({cf}) ===")

    sh, tab, post = sampler_health(r)
    ic, idata, loo_i, kh = info_criteria(r, post)
    pp, pit, tt = ppc(r)
    tab_age = pit_bins(r['age'], pit, np.arange(0, 16, 2)) if r['age'] is not None else pd.DataFrame()
    tab_mass = pit_bins(r['log_m'], pit, np.arange(9.5, 12.01, 0.25))

    lines = []
    lines.append('1. Sampler health')
    lines.append(f"   {sh['n_chains']} chains, {sh['n_draws']} draws; divergences {sh['divergences']}; "
                 f"max tree depth hits {sh['treedepth_hits']}; min E-BFMI {sh['ebfmi_min']:.2f} (want > 0.3)")
    lines.append(f"   max R_hat {sh['rhat_max']:.4f} (want < 1.01); min ESS bulk {sh['ess_bulk_min']:.0f}, "
                 f"tail {sh['ess_tail_min']:.0f} (want > 400)")
    lines.append(tab.round(4).to_string())
    lines.append('\n2. Information criteria (lower is better; only compare fits to the same galaxies)')
    lines.append(f"   N = {ic['N']}, k = {ic['k']}, ln L_max = {ic['lnL_max']:.2f}, <ln L> = {ic['lnL_mean']:.2f}")
    lines.append(f"   AIC  = {ic['AIC']:.2f}   AICc = {ic['AICc']:.2f}   BIC = {ic['BIC']:.2f}")
    lines.append(f"   DIC  = {ic['DIC']:.2f}  (p_D = {ic['p_DIC']:.2f})")
    lines.append(f"   WAIC = {ic['WAIC']:.2f}  (elpd {ic['elpd_waic']:.2f} +- {ic['se_waic']:.2f}, p_waic {ic['p_waic']:.2f})")
    lines.append(f"   LOOIC= {ic['LOOIC']:.2f}  (elpd {ic['elpd_loo']:.2f} +- {ic['se_loo']:.2f}, p_loo {ic['p_loo']:.2f}); "
                 f"Pareto k > 0.7: {ic['pareto_k_gt0.7']}, > 1: {ic['pareto_k_gt1']}")
    lines.append('\n3. Posterior predictive checks')
    lines.append(f"   PIT: KS D = {pp['PIT_KS_D']:.3f}, p = {pp['PIT_KS_p']:.3g}; "
                 f"frac PIT < 0.025: {pp['PIT_frac_lt0.025']:.3f}, > 0.975: {pp['PIT_frac_gt0.975']:.3f} (expect 0.025 each)")
    lines.append('   test statistics (p = P(T_rep >= T_obs); extreme if < 0.025 or > 0.975):')
    for t in tt:
        flag = '  <--' if (t['p_value'] < 0.025 or t['p_value'] > 0.975) else ''
        lines.append(f"     {t['stat']:<15} obs {t['observed']:.4f}   rep {t['rep_median']:.4f} "
                     f"[{t['rep_lo']:.4f}, {t['rep_hi']:.4f}]   p = {t['p_value']:.3f}{flag}")
    if len(tab_age):
        lines.append('   PIT by age bin:'); lines.append(tab_age.round(3).to_string(index=False))
    lines.append('   PIT by mass bin:'); lines.append(tab_mass.round(3).to_string(index=False))
    report = '\n'.join(lines)
    print(report)
    with open(f"{cfg['results_folder']}/Outputs/{cfg['outfile_stem']}_diagnostics.txt", 'w') as f:
        f.write(f"Diagnostics for {r['name']} ({cf})\n\n" + report + '\n')
    pd.DataFrame({'PIT': pit, 'elpd_loo_i': loo_i, 'pareto_k': kh, 'lambda_r': r['lam'],
                  'log_m': r['log_m'], 'age': r['age'] if r['age'] is not None else np.nan}).to_csv(
        f"{cfg['results_folder']}/Outputs/{cfg['outfile_stem']}_pointwise_diagnostics.csv", index=False)
    make_plots(r, ic, loo_i, kh, pit, tt, tab_age, tab_mass, post)

    row = dict(model=r['name'], config=cf)
    row.update(sh); row.update(ic); row.update({k: v for k, v in pp.items()})
    results.append(row)
    loos[r['name']] = idata

if len(results) > 1:
    tab = pd.DataFrame(results).set_index('model')
    cols = ['N', 'k', 'lnL_max', 'AIC', 'AICc', 'BIC', 'DIC', 'WAIC', 'LOOIC', 'se_loo', 'p_loo',
            'pareto_k_gt0.7', 'PIT_KS_p', 'divergences', 'rhat_max']
    print('\n=== Model comparison ===')
    if tab.N.nunique() > 1:
        print('WARNING: the models were fitted to different numbers of galaxies; the criteria are not comparable')
    print(tab[cols].round(2).to_string())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cmp = az.compare(loos, ic='loo')
    print('\nPSIS-LOO comparison (elpd_diff in units of log-likelihood; se in dse):')
    print(cmp.round(2).to_string())
    if args.compare_out:
        tab[cols].to_csv(args.compare_out)
        cmp.to_csv(args.compare_out.replace('.csv', '_loo.csv'))
