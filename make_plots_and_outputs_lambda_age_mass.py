import numpy as np
import matplotlib.pyplot as plt
#import pandas_tools as P
from astropy.table import Table
import seaborn as sns
import scipy.stats as stats
import corner
import pandas as pd
import yaml
import os
import argparse
from scipy.stats import gaussian_kde


"""
After fitting a mixture model on some input lambda_r, mass, age ... etc data using the provided Stan files, make plots and outputs 
This is based on the original version by Sam Vaughan that just does spin vs mass.
"""

parser = argparse.ArgumentParser(description='Make plots and table from a mixture model fit to some data')
parser.add_argument("config_filename", help='location of the config file')

args = parser.parse_args()
config_filename = args.config_filename

with open(config_filename, "r") as f:
    config = yaml.safe_load(f)

data_filename = config['data_filename']
lambda_r_column_name = config['lambda_r_column_name']
mass_column_name = config['mass_column_name']
age_column_name = config['age_column_name']

if config['subsample']:
    data_df = pd.read_csv(f"{config['results_folder']}/Outputs/subsample.csv")
else:
    # no longer use pandas_tools
    table_data = Table.read(data_filename, format='fits')
    data_df = table_data.to_pandas()
    #data_df = P.load_FITS_table_in_pandas(data_filename)
    data_df = data_df[eval(config['mask'])]
N_rows = len(data_df)
N_samples = 2000
print(f"We have {N_rows} rows of data")


# Get the columns and put into a numpy array:
lambda_r = data_df[lambda_r_column_name]
log_m = data_df[mass_column_name]
# add a new linear age column:
data_df['age_linear'] = 10**(data_df[age_column_name]-9.0)
age = data_df['age_linear'] # table has log(age)
# get mean mass and age, as the models are adjusted for these:
mean_log_m = log_m.mean()
mean_age = age.mean()

## Get the results
samples = pd.read_csv(f"{config['results_folder']}/Chains/{config['outfile_stem']}_samples.csv")
posterior_predctive_checks = samples.loc[:, 'x_tilde[1]':f'x_tilde[{N_rows}]']
posterior_predctive_SR_flag = samples.loc[:, 'SR_flag[1]':f'SR_flag[{N_rows}]']
lambdas = samples.loc[:, 'lambda[1]':f'lambda[{N_rows}]']
N_ppcs = posterior_predctive_checks.shape[0]

# output results arrays.  
print(posterior_predctive_SR_flag)
print(posterior_predctive_checks)
print(lambdas)
print('N_ppcs:',N_ppcs)

# also useful to provide sums and means of various quantities

# setup plotting config:
plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 8, # <-- Adjust font size
})

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
######## Posterior Predictive Checks
# A three panel plot with the FR/SR KDEs, the p(SR) as a function of mass and the histogram of PPCs

# make a figure that has 3 rows and 2 cols.  axs is an array in this case of size (nrow,ncol)
#fig, axs = plt.subplots(ncols=2, nrows=3, figsize=(4, 13))
fig, axs = plt.subplots(ncols=2, nrows=4, figsize=(6.4, 6.4))
print("Making Histogram PPC plot...")
#if config['publication_style']:
#    plt.style.use('publication')
#else:
#    plt.style.use('default')
    
_, bins, _ = axs[0,0].hist(lambda_r, bins='fd', histtype='step', linewidth=3.0, edgecolor='k', zorder=1, density=True)
_, bins, _ = axs[0,0].hist(lambda_r, bins='fd', facecolor='lightgrey', linewidth=0.0, density=True)
for i in range(N_ppcs):
    axs[0,0].hist(posterior_predctive_checks.iloc[i], bins='fd', histtype='step', linewidth=0.5, alpha=0.05, color='orange', zorder=10, density=True)
axs[0,0].set_xlabel(r'$\lambda_R$')


print("Making the mass vs SR probability plot...")

def sigmoid(mass, mu, sigma): 
    return 1/(1+np.exp(-(mass-mu)/sigma))

# General gate, covering all the model variants (m, a = mass and age centred on the sample means):
#   p(SR) = f0(a) + (1 - f0(a)) / (1 + exp(-[(m - mu)/sigma + gamma_age*a]))
#   f0(a) = f0 (constant floor), or inv_logit(phi0 + phi1*a) (age-dependent floor), or 0 (no floor);
#   gamma_age = 0 if the model has no age term in the logistic.
cols = samples.columns
MU_s = samples['mu'].values
SIG_s = np.exp(samples['log_sigma'].values)
has_phi = 'phi0' in cols
has_f0 = ('f0' in cols) or has_phi
age_gate = ('gamma_age' in cols) or has_phi
f0_s = samples['f0'].values if 'f0' in cols else np.zeros(len(samples))
g_s = samples['gamma_age'].values if 'gamma_age' in cols else np.zeros(len(samples))
phi0_s = samples['phi0'].values if has_phi else np.zeros(len(samples))
phi1_s = samples['phi1'].values if has_phi else np.zeros(len(samples))
all_draws = np.arange(len(samples))
# FR upper cutoff (scaled-beta models): lambda_R(FR) = lmax_FR * Beta(A_FR, B_FR); 1 if the model has none.
# The FR mean and std dev are then lmax_FR times those of the unscaled beta.
has_cut = 'lmax_FR' in cols
lmax_s = samples['lmax_FR'].values if has_cut else np.ones(len(samples))
def gate_d(mc, ac, i):
    """p(SR) at centred mass mc and centred age ac for posterior draw(s) i (int, or an index
    array shaped to broadcast against mc/ac, e.g. all_draws[:, None])."""
    floor = 1.0/(1.0 + np.exp(-(phi0_s[i] + phi1_s[i]*ac))) if has_phi else f0_s[i]
    return floor + (1.0 - floor)/(1.0 + np.exp(-((mc - MU_s[i])/SIG_s[i] + g_s[i]*ac)))
# ages (Gyr) at which to show age-dependent gates, as well as the mean age:
gate_ages = [2.0, 12.0]

mm = np.linspace(log_m.min(), log_m.max(), 1000)
ma = np.linspace(age.min(), age.max(), 1000)

for i in range(100):
    random = np.random.randint(0, 2000)
    axs[1,0].plot(mm, gate_d(mm - mean_log_m, 0.0, random), c='k', alpha=0.1)
# plot the mean relation from the samples:
axs[1,0].plot(mm, np.median(gate_d((mm - mean_log_m)[None, :], 0.0, all_draws[:, None]), axis=0), c='firebrick', linewidth=2.0)
if age_gate:
    # age-dependent gate: the curves above are at the mean age; add the median at young and old ages
    for ag, ls in zip(gate_ages, ('--', ':')):
        axs[1,0].plot(mm, np.median(gate_d((mm - mean_log_m)[None, :], ag - mean_age, all_draws[:, None]), axis=0), c='firebrick', ls=ls, linewidth=1.5, label=f'{ag:.0f} Gyr')
    axs[1,0].legend(fontsize=7, loc='upper left')
axs[1,0].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
axs[1,0].set_ylabel(r'$p(\mathrm{SR})$')
print("...Done")

print('Making the plot of the mean spin relation for SR and FRs vs mass...')
# note that the mean of a beta dist is alpha/(alpha+beta)
# use the same axis as for the plot above, plotting 100 relations and the mean
#
# function for quadratic relation (can be used for mass age etc)
def logalphabeta(mass, a, b, c):
    return a+b*mass+c*mass*mass

# linear:
def logalphabeta_lin(mass, a, b):
    return a+b*mass

# constant (do mass-mass to give the array the same size):
def logalphabeta_con(mass, a):
    return a + mass-mass


for i in range(100):
    random = np.random.randint(0, 2000)
    # case for quadratic alpha dep:
    #alpha = np.exp(logalphabeta(ma-mean_age,samples.loc[samples.index[random],'c_SR'],samples.loc[samples.index[random],'d_SR'],samples.loc[samples.index[random],'e_SR']))
    #beta  = np.exp(logalphabeta(ma-mean_age,samples.loc[samples.index[random],'intercept_SR'],samples.loc[samples.index[random],'m_SR'],samples.loc[samples.index[random],'m_SR_2']))
    #case for linear alpha dep: 
    #alpha = np.exp(logalphabeta_lin(ma-mean_age,samples.loc[samples.index[random],'c_SR'],samples.loc[samples.index[random],'d_SR']))
    #beta  = np.exp(logalphabeta_lin(ma-mean_age,samples.loc[samples.index[random],'intercept_SR'],samples.loc[samples.index[random],'m_SR']))
    #case for const alpha dep: 
    alpha = np.exp(logalphabeta_con(ma-mean_age,samples.loc[samples.index[random],'a_a_SR']))
    beta  = np.exp(logalphabeta_con(ma-mean_age,samples.loc[samples.index[random],'a_b_SR']))
    mean = alpha/(alpha+beta)
    stdev = np.sqrt(alpha*beta/((alpha+beta)*(alpha+beta)*(alpha+beta+1)))
    axs[2,0].plot(ma,mean, c='k', alpha=0.1)
    # plot std dev:
    axs[0,1].plot(ma,stdev, c='r', alpha=0.1)
# plot the mean relation from the samples:
# quadratic:
#malpha = np.exp(logalphabeta(ma-mean_age,samples['c_SR'].mean(),samples['d_SR'].mean(),samples['e_SR'].mean()))
#mbeta  = np.exp(logalphabeta(ma-mean_age,samples['intercept_SR'].mean(),samples['m_SR'].mean(),samples['m_SR_2'].mean()))
# linear:
#malpha = np.exp(logalphabeta_lin(ma-mean_age,samples['c_SR'].mean(),samples['d_SR'].mean()))
#mbeta  = np.exp(logalphabeta_lin(ma-mean_age,samples['intercept_SR'].mean(),samples['m_SR'].mean()))
# constant:
malpha = np.exp(logalphabeta_con(ma-mean_age,samples['a_a_SR'].mean()))
mbeta  = np.exp(logalphabeta_con(ma-mean_age,samples['a_b_SR'].mean()))
mean = malpha/(malpha+mbeta)
axs[2,0].plot(ma,mean, c='firebrick', linewidth=2.0)
axs[2,0].scatter(age, lambda_r, c='k', alpha=0.1, s=10, linewidths=0)
axs[2,0].set_xlim(0.0,14.0)
axs[2,0].set_ylim(0.0, 1.0)
#axs[2,0].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
axs[2,0].set_xlabel(r'age (Gyr)')
axs[2,0].set_ylabel(r'mean $\lambda_R(\mathrm{SR})$')

for i in range(100):
    random = np.random.randint(0, 2000)
    alpha = np.exp(logalphabeta(ma-mean_age,samples.loc[samples.index[random],'a_a_FR'],samples.loc[samples.index[random],'b_a_FR'],samples.loc[samples.index[random],'c_a_FR']))
    beta  = np.exp(logalphabeta(ma-mean_age,samples.loc[samples.index[random],'a_b_FR'],samples.loc[samples.index[random],'b_b_FR'],samples.loc[samples.index[random],'c_b_FR']))
    mean = lmax_s[random] * alpha/(alpha+beta)
    stdev = lmax_s[random] * np.sqrt(alpha*beta/((alpha+beta)*(alpha+beta)*(alpha+beta+1)))
    axs[2,1].plot(ma,mean, c='k', alpha=0.1)
    # plot std dev:
    axs[0,1].plot(ma,stdev, c='b', alpha=0.1)
# plot the mean relation from the samples:
malpha = np.exp(logalphabeta(ma-mean_age,samples['a_a_FR'].mean(),samples['b_a_FR'].mean(),samples['c_a_FR'].mean()))
mbeta  = np.exp(logalphabeta(ma-mean_age,samples['a_b_FR'].mean(),samples['b_b_FR'].mean(),samples['c_b_FR'].mean()))
mean = lmax_s.mean() * malpha/(malpha+mbeta)
axs[2,1].plot(ma,mean, c='firebrick', linewidth=2.0)    
axs[2,1].scatter(age, lambda_r, c='k', alpha=0.1, s=10, linewidths=0)
axs[2,1].set_xlim(0.0, 14.0)
axs[2,1].set_ylim(0.0, 1.0)
#axs[2,1].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
axs[2,1].set_xlabel(r'Age (Gyr)')
axs[2,1].set_ylabel(r'mean $\lambda_R(\mathrm{FR})$')

# plot the std dev of the beta dists (in axs[0,1]).  Actually, already done it above, but sort out labels etc:
#axs[0,1].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
axs[0,1].set_xlabel(r'Age (Gyr)')
axs[0,1].set_ylabel(r'std dev $\lambda_R$')



#### Use the PPC checks from the Stan model
print("Making lamda/age plot...")
def get_PPC_draws(index, mask_value):

    x = age.loc[posterior_predctive_SR_flag.values[index, :] == mask_value]
    y = posterior_predctive_checks.values[index, posterior_predctive_SR_flag.values[index, :] == mask_value] 

    return x, y


# Posterior Predictive Checks on the 2D lambda/age plot
all_ys_SRs=[] 
all_xs_SRs=[] 

all_ys_FRs=[] 
all_xs_FRs=[] 


for i in range(N_samples):
    # SR_flag = 0 if for objects that are SRs 
    x, y = get_PPC_draws(i, 0) 
    all_xs_SRs.extend(list(x.values)) 
    all_ys_SRs.extend(list(y)) 

    # SR_flag = 1 if for objects that are FRs 
    x, y = get_PPC_draws(i, 1) 
    all_xs_FRs.extend(list(x.values)) 
    all_ys_FRs.extend(list(y)) 


print(np.size(all_xs_SRs))
print(np.size(all_xs_FRs))
    
random_samples = np.random.choice(np.arange(len(all_xs_SRs)), size=10000)
all_xs_SRs_r = np.array(all_xs_SRs)[random_samples]
all_ys_SRs_r = np.array(all_ys_SRs)[random_samples]

random_samples = np.random.choice(np.arange(len(all_xs_FRs)), size=10000)
all_xs_FRs_r = np.array(all_xs_FRs)[random_samples]
all_ys_FRs_r = np.array(all_ys_FRs)[random_samples]

# set set original lists as arrays:
all_xs_SRs = np.array(all_xs_SRs)
all_ys_SRs = np.array(all_ys_SRs)
all_xs_FRs = np.array(all_xs_FRs)
all_ys_FRs = np.array(all_ys_FRs)

# And now plot them on the lambda-epsilon plot
#print(np.shape(axs))
axs[1,1] = sns.kdeplot(x=all_xs_FRs_r, y=all_ys_FRs_r, cmap='Blues', fill=True, thresh=0.05, label='FRs/ORs', ax=axs[1,1])
axs[1,1] = sns.kdeplot(x=all_xs_SRs_r, y=all_ys_SRs_r, cmap='Reds', fill=True, thresh=0.05, label='SRs/NORs', ax=axs[1,1])
axs[1,1].scatter(age, lambda_r, c='k', alpha=0.1, s=10, linewidths=0)
axs[1,1].set_xlim(0, 14.0)
axs[1,1].set_ylim(0.0, 1.0)
#axs[1,1].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
axs[1,1].set_xlabel(r'Age (Gyr)')
axs[1,1].set_ylabel(r'$\lambda_R$')
# need to manually add legend, as seaborn does not alwasys properly add labels:
axs[1,1].legend(
    handles=[
        plt.Line2D([0], [0], color='blue', lw=2, label='FRs'),
        plt.Line2D([0], [0], color='red', lw=2, label='SRs'),
    ],
    fontsize=8
)
#axs[1,1].legend(fontsize=15)

print("...Done")

print("Making the age vs SR probability plots...")
# [3,0] p(SR) against age at fixed stellar masses (median and 68% band over posterior draws).
# For gates without an age term these curves are flat.
gate_masses = [10.0, 10.5, 11.0, 11.5]
gate_mcols = ['tab:blue', 'tab:green', 'tab:orange', 'firebrick']
ma_c = (ma - mean_age)[None, :]
for mt, col in zip(gate_masses, gate_mcols):
    pa = gate_d(mt - mean_log_m, ma_c, all_draws[:, None])
    lo, med, hi = np.percentile(pa, [16, 50, 84], axis=0)
    axs[3,0].fill_between(ma, lo, hi, color=col, alpha=0.25, linewidth=0)
    axs[3,0].plot(ma, med, c=col, linewidth=1.5, label=f'log M* = {mt:.1f}')
axs[3,0].set_xlim(0.0, 14.0)
axs[3,0].set_ylim(0.0, 1.0)
axs[3,0].set_xlabel(r'Age (Gyr)')
axs[3,0].set_ylabel(r'$p(\mathrm{SR})$')
axs[3,0].legend(fontsize=6, loc='upper left')

# [3,1] p(SR) averaged over the masses of the galaxies in each 2 Gyr age bin (the gate's predicted SR fraction
# for the observed mass distribution), median and 68/95% bands, with the observed fraction of lambda_R < 0.15 for reference.
age_v, logm_v, lam_v = np.asarray(age, float), np.asarray(log_m, float), np.asarray(lambda_r, float)
abin = np.arange(0.0, 14.01, 2.0)
acen = 0.5 * (abin[1:] + abin[:-1])
fsr = np.full((len(all_draws), len(acen)), np.nan)
flow = np.full(len(acen), np.nan)
nbin = np.zeros(len(acen), dtype=int)
for k in range(len(acen)):
    sel = (age_v >= abin[k]) & (age_v < abin[k+1])
    nbin[k] = sel.sum()
    if nbin[k] < 10:
        continue
    fsr[:, k] = gate_d((logm_v[sel] - mean_log_m)[None, :], (age_v[sel] - mean_age)[None, :], all_draws[:, None]).mean(axis=1)
    flow[k] = np.mean(lam_v[sel] < 0.15)
okk = nbin >= 10
q = np.percentile(fsr[:, okk], [2.5, 16, 50, 84, 97.5], axis=0)
axs[3,1].fill_between(acen[okk], q[0], q[4], color='firebrick', alpha=0.2, linewidth=0)
axs[3,1].fill_between(acen[okk], q[1], q[3], color='firebrick', alpha=0.4, linewidth=0)
axs[3,1].plot(acen[okk], q[2], c='firebrick', linewidth=1.5, marker='o', ms=3, label=r'$\langle p(\mathrm{SR})\rangle$ (gate)')
axs[3,1].plot(acen[okk], flow[okk], c='k', ls='none', marker='s', ms=3, label=r'frac. $\lambda_R<0.15$')
axs[3,1].set_xlim(0.0, 14.0)
axs[3,1].set_ylim(0.0, None)
axs[3,1].set_xlabel(r'Age (Gyr)')
axs[3,1].set_ylabel(r'mean $p(\mathrm{SR})$ in age bin')
axs[3,1].legend(fontsize=6, loc='upper left')
print("...Done")

for ax in axs.flat:
    #ax.set_box_aspect(1)
    ax.tick_params(which='both', axis='both', direction='in')
fig.tight_layout()
fig.savefig(f"{config['results_folder']}/Plots/{config['outfile_stem']}_three_panel_combined.pdf", bbox_inches='tight')

#
# make a second fig that looks at the distribution as a function of age and plots the spin distributions for FR and SR
# populations in age bins.  Can use the samples in the kde plot above, but bin
n_age_bin = 7
agebinsize = 2 #Gyr

# KS test per bin: one-sample KS of the observed lambda_R in the bin against the bin's posterior predictive
# distribution, i.e. the pooled x_tilde draws of the same galaxies (the black curve in each panel).
ppc_arr = posterior_predctive_checks.values
def ks_bin(sel):
    sel = np.asarray(sel)
    obs = np.asarray(lambda_r, float)[sel]
    pooled = np.sort(ppc_arr[:, sel].ravel())
    res = stats.kstest(obs, lambda v: np.searchsorted(pooled, v, side='right') / len(pooled))
    return res.statistic, res.pvalue
def ks_label(sel):
    D, pv = ks_bin(sel)
    ptxt = f'{pv:.2f}' if pv >= 0.01 else f'{pv:.1e}'
    return f'KS D={D:.3f}, p={ptxt}', ('firebrick' if pv < 0.01 else 'k')
fig2, axs2 = plt.subplots(ncols=3, nrows=3)
for i in range(n_age_bin):
    amin = i*agebinsize
    amax = (i+1)*agebinsize
    # define index for data that is in this age range:
    lambda_r_subset = data_df[(data_df['age_linear'] > amin) & (data_df['age_linear'] < amax)][lambda_r_column_name] 
    #idx = np.where((age > amin) & (age < amax))
    # set column and row values based on index i:
    icol = i%3
    irow = int(i/3)
    print(i,irow,icol)
    #_, bins, _ = axs2[irow,icol].hist(lambda_r_subset, bins='fd', histtype='step', linewidth=10.0, edgecolor='k', zorder=1, density=True)
    # make the histogram.  Note that the bins='fd' option generates variable bins based on numbers and sampling.
    weights = np.ones_like(lambda_r_subset)/(len(lambda_r))
    nbins = 20
    dx = 1.0/float(nbins)
    _, bins, _ = axs2[irow,icol].hist(lambda_r_subset, bins=nbins,range=[0,1], facecolor='lightgrey', linewidth=0.0, density=False,weights=weights)
    # add labels:
    label = f"{amin:2.0f}$<$age$<${amax:2.0f}Gyr"
    axs2[irow,icol].text(0.05,0.85,label,transform=axs2[irow,icol].transAxes)
    kst, kcol = ks_label((age > amin) & (age < amax))
    axs2[irow,icol].text(0.05, 0.72, kst, transform=axs2[irow,icol].transAxes, fontsize=6, color=kcol)

    # now plot the KDEs of the model.
    idxFR = np.where((all_xs_FRs > amin) & (all_xs_FRs < amax))
    idxSR = np.where((all_xs_SRs > amin) & (all_xs_SRs < amax))
    print(len(all_ys_FRs[idxFR]))
    # calculate weights
    weights1 = np.ones_like(all_ys_FRs[idxFR])/(len(all_xs_FRs)+len(all_xs_SRs))
    weights2 = np.ones_like(all_ys_SRs[idxSR])/(len(all_xs_FRs)+len(all_xs_SRs))
    weights3 = np.ones_like(all_ys_SRs[idxSR])/(len(all_xs_FRs)+len(all_xs_SRs))
    #_, bins, _ = axs2[irow,icol].hist(all_ys_FRs[idxFR], bins=20, range=[0,1], edgecolor='blue', linewidth=1.0,density=False,histtype='step',weights=weights1)

    #make a KDE
    kde1 = gaussian_kde(all_ys_FRs[idxFR],weights=weights1)
    kde2 = gaussian_kde(all_ys_SRs[idxSR],weights=weights2)
    x = np.linspace(0, 1, 300)
    y1 = kde1(x)*len(all_xs_FRs[idxFR])/(len(all_xs_FRs)+len(all_xs_SRs))*dx
    y2 = kde2(x)*len(all_xs_SRs[idxSR])/(len(all_xs_FRs)+len(all_xs_SRs))*dx
    axs2[irow,icol].plot(x,y1, color='blue', label='FRs (smooth)')
    axs2[irow,icol].plot(x, y2, color='red', label='SRs (smooth)')
    axs2[irow,icol].plot(x, y1+y2, color='black', label='SRs (smooth)')
    # make room for labels in the plotting:
    ymin, ymax = axs2[irow,icol].get_ylim()
    yrange=ymax-ymin
    axs2[irow,icol].set(xlim=[0,1],ylim=[0,ymax*1.4],xlabel=r'$\lambda_R$')
    

fig2.tight_layout()
fig2.savefig(f"{config['results_folder']}/Plots/{config['outfile_stem']}_age_hist.pdf", bbox_inches='tight')


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
######## Same diagnostics against stellar mass (_three_panel_combined_mass.pdf):
#  [0,0] mean lambda_R in mass bins: data (+- SE) vs the posterior predictive mixture (90% band), so the
#        mass trend of the full model can be checked directly;
#  [0,1] std dev of the SR and FR beta distributions vs mass (FR at the mean age);
#  [1,0] p(SR) vs mass (the gate), with the galaxy mass distribution;
#  [1,1] KDEs of the posterior predictive FR and SR draws in the lambda_R-mass plane, with the data;
#  [2,0] mean lambda_R of the SRs vs mass (a constant in this model);
#  [2,1] mean lambda_R of the FRs vs mass: conditional at the mean age (as in the age plots, grey/red) and
#        the marginal model mean averaged over the galaxies in each mass bin at their own ages (blue dashed),
#        which is what the data scatter should follow given the mass-age correlation.
# Model masses are centred on the mean log mass of the sample, as in the fit.
print('Making the mass version of the three panel plot...')
mm_c = mm - mean_log_m
n_draw = len(samples)
fig3, axs3 = plt.subplots(ncols=2, nrows=3)

# [0,0] binned mean lambda: data vs posterior predictive
mbins = np.arange(9.5, 11.81, 0.2)
mcen = 0.5*(mbins[1:]+mbins[:-1])
ib = np.digitize(log_m.values, mbins)-1
okb = [k for k in range(len(mcen)) if np.sum(ib == k) >= 5]
dmean = np.array([lambda_r.values[ib == k].mean() for k in okb])
dse = np.array([lambda_r.values[ib == k].std()/np.sqrt(np.sum(ib == k)) for k in okb])
sel = np.random.choice(N_ppcs, size=min(500, N_ppcs), replace=False)
xt = posterior_predctive_checks.values[sel]
rmean = np.array([[x[ib == k].mean() for k in okb] for x in xt])
axs3[0,0].fill_between(mcen[okb], np.percentile(rmean, 5, axis=0), np.percentile(rmean, 95, axis=0), color='orange', alpha=0.4, label='model (90\\%)' if plt.rcParams['text.usetex'] else 'model (90%)')
axs3[0,0].plot(mcen[okb], np.median(rmean, axis=0), c='orange')
axs3[0,0].errorbar(mcen[okb], dmean, yerr=dse, fmt='o', c='k', ms=3, label='data')
axs3[0,0].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
axs3[0,0].set_ylabel(r'mean $\lambda_R$')
axs3[0,0].legend(fontsize=7)

# [0,1] and [2,0], [2,1]: SR and FR beta distributions vs mass
def beta_mean_sd(la, lb):
    a = np.exp(la); b = np.exp(lb)
    return a/(a+b), np.sqrt(a*b/((a+b)**2*(a+b+1)))

for i in range(100):
    r = samples.iloc[np.random.randint(0, n_draw)]
    msr, ssr = beta_mean_sd(logalphabeta_con(mm_c, r['a_a_SR']), logalphabeta_con(mm_c, r['a_b_SR']))
    mfr, sfr = beta_mean_sd(logalphabeta(mm_c, r['a_a_FR'], r['d_a_FR'], r['e_a_FR']),
                            logalphabeta(mm_c, r['a_b_FR'], r['d_b_FR'], r['e_b_FR']))
    mfr, sfr = mfr * r.get('lmax_FR', 1.0), sfr * r.get('lmax_FR', 1.0)
    axs3[0,1].plot(mm, ssr, c='r', alpha=0.1)
    axs3[0,1].plot(mm, sfr, c='b', alpha=0.1)
    axs3[2,0].plot(mm, msr, c='k', alpha=0.1)
    axs3[2,1].plot(mm, mfr, c='k', alpha=0.1)
msr, _ = beta_mean_sd(logalphabeta_con(mm_c, samples['a_a_SR'].mean()), logalphabeta_con(mm_c, samples['a_b_SR'].mean()))
mfr, _ = beta_mean_sd(logalphabeta(mm_c, samples['a_a_FR'].mean(), samples['d_a_FR'].mean(), samples['e_a_FR'].mean()),
                      logalphabeta(mm_c, samples['a_b_FR'].mean(), samples['d_b_FR'].mean(), samples['e_b_FR'].mean()))
axs3[2,0].plot(mm, msr, c='firebrick', linewidth=2.0)
axs3[2,1].plot(mm, lmax_s.mean() * mfr, c='firebrick', linewidth=2.0, label='at mean age')
axs3[0,1].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
axs3[0,1].set_ylabel(r'std dev $\lambda_R$')

# marginal FR mean: each galaxy's FR mean at its own mass and age (posterior mean parameters),
# averaged in mass bins
pm = samples[['a_a_FR', 'b_a_FR', 'c_a_FR', 'd_a_FR', 'e_a_FR', 'a_b_FR', 'b_b_FR', 'c_b_FR', 'd_b_FR', 'e_b_FR']].mean()
ac = (age - mean_age).values
mc = (log_m - mean_log_m).values
gal_mfr, _ = beta_mean_sd(pm.a_a_FR + pm.b_a_FR*ac + pm.c_a_FR*ac**2 + pm.d_a_FR*mc + pm.e_a_FR*mc**2,
                          pm.a_b_FR + pm.b_b_FR*ac + pm.c_b_FR*ac**2 + pm.d_b_FR*mc + pm.e_b_FR*mc**2)
gal_mfr = lmax_s.mean() * gal_mfr
axs3[2,1].plot(mcen[okb], [gal_mfr[ib == k].mean() for k in okb], 'b--', linewidth=1.5, label='averaged over ages')
axs3[2,1].legend(fontsize=7, loc='lower left')
for ax, lab in ((axs3[2,0], r'mean $\lambda_R(\mathrm{SR})$'), (axs3[2,1], r'mean $\lambda_R(\mathrm{FR})$')):
    ax.scatter(log_m, lambda_r, c='k', alpha=0.1, s=10, linewidths=0)
    ax.set_xlim(9.5, 11.8); ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r'$\log_{10}(M_*/M_{\odot})$'); ax.set_ylabel(lab)

# [1,0] p(SR) vs mass
for i in range(100):
    jr = np.random.randint(0, n_draw); r = samples.iloc[jr]
    axs3[1,0].plot(mm, gate_d(mm_c, 0.0, jr), c='k', alpha=0.1)
axs3[1,0].plot(mm, np.median(gate_d(mm_c[None, :], 0.0, all_draws[:, None]), axis=0), c='firebrick', linewidth=2.0)
if age_gate:
    for ag, ls in zip(gate_ages, ('--', ':')):
        axs3[1,0].plot(mm, np.median(gate_d(mm_c[None, :], ag - mean_age, all_draws[:, None]), axis=0), c='firebrick', ls=ls, linewidth=1.5, label=f'{ag:.0f} Gyr')
    axs3[1,0].legend(fontsize=7, loc='upper left')
axh = axs3[1,0].twinx()
axh.hist(log_m, bins=30, color='0.8', zorder=0)
axh.set_yticks([])
axs3[1,0].set_zorder(axh.get_zorder()+1); axs3[1,0].patch.set_visible(False)
axs3[1,0].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
axs3[1,0].set_ylabel(r'$p(\mathrm{SR})$')

# [1,1] KDEs of the posterior predictive draws in the lambda-mass plane
def get_PPC_draws_mass(index, mask_value):
    m = posterior_predctive_SR_flag.values[index, :] == mask_value
    return log_m.values[m], posterior_predctive_checks.values[index, m]

xs_SR, ys_SR, xs_FR, ys_FR = [], [], [], []
for i in np.random.choice(N_ppcs, size=min(N_samples, N_ppcs), replace=False):
    x, y = get_PPC_draws_mass(i, 0); xs_SR.extend(x); ys_SR.extend(y)
    x, y = get_PPC_draws_mass(i, 1); xs_FR.extend(x); ys_FR.extend(y)
xs_SR, ys_SR, xs_FR, ys_FR = map(np.array, (xs_SR, ys_SR, xs_FR, ys_FR))
rs = np.random.choice(len(xs_FR), size=10000)
sns.kdeplot(x=xs_FR[rs], y=ys_FR[rs], cmap='Blues', fill=True, thresh=0.05, ax=axs3[1,1])
rs = np.random.choice(len(xs_SR), size=10000)
sns.kdeplot(x=xs_SR[rs], y=ys_SR[rs], cmap='Reds', fill=True, thresh=0.05, ax=axs3[1,1])
axs3[1,1].scatter(log_m, lambda_r, c='k', alpha=0.1, s=10, linewidths=0)
axs3[1,1].set_xlim(9.5, 11.8); axs3[1,1].set_ylim(0.0, 1.0)
axs3[1,1].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$'); axs3[1,1].set_ylabel(r'$\lambda_R$')
axs3[1,1].legend(handles=[plt.Line2D([0], [0], color='blue', lw=2, label='FRs'),
                          plt.Line2D([0], [0], color='red', lw=2, label='SRs')], fontsize=8)

for ax in axs3.flat:
    ax.tick_params(which='both', axis='both', direction='in')
fig3.tight_layout()
fig3.savefig(f"{config['results_folder']}/Plots/{config['outfile_stem']}_three_panel_combined_mass.pdf", bbox_inches='tight')
print("...Done")

#
# As the age histogram figure, but in bins of stellar mass (_mass_hist.pdf): lambda_R histogram of the data
# in each mass bin (as a fraction of the whole sample) with the posterior predictive FR, SR and total
# distributions (KDEs of the predictive draws in the lambda_R-mass plane made above, xs_FR etc.).
print('Making the mass binned histogram plot...')
massbins = np.arange(9.5, 11.76, 0.25)
fig4, axs4 = plt.subplots(ncols=3, nrows=3)
n_all = len(xs_FR)+len(xs_SR)
nbins = 20
dx = 1.0/float(nbins)
x = np.linspace(0, 1, 300)
for i, (mmin, mmax) in enumerate(zip(massbins[:-1], massbins[1:])):
    ax = axs4[i//3, i%3]
    lambda_r_subset = lambda_r[(log_m > mmin) & (log_m < mmax)]
    weights = np.ones_like(lambda_r_subset)/(len(lambda_r))
    ax.hist(lambda_r_subset, bins=nbins, range=[0,1], facecolor='lightgrey', linewidth=0.0, density=False, weights=weights)
    ax.text(0.05, 0.85, f"{mmin:.2f}$<$log M$_*<${mmax:.2f}  (N={len(lambda_r_subset)})", transform=ax.transAxes, fontsize=6)
    kst, kcol = ks_label((log_m > mmin) & (log_m < mmax))
    ax.text(0.05, 0.75, kst, transform=ax.transAxes, fontsize=6, color=kcol)
    # model KDEs; a component with (almost) no predictive draws in this bin contributes zero:
    ytot = np.zeros_like(x)
    for xs_, ys_, col in ((xs_FR, ys_FR, 'blue'), (xs_SR, ys_SR, 'red')):
        idx = (xs_ > mmin) & (xs_ < mmax)
        if idx.sum() >= 20 and np.std(ys_[idx]) > 0:
            y = gaussian_kde(ys_[idx])(x)*idx.sum()/n_all*dx
        else:
            y = np.zeros_like(x)
        ax.plot(x, y, color=col)
        ytot += y
    ax.plot(x, ytot, color='black')
    ymin, ymax = ax.get_ylim()
    ax.set(xlim=[0,1], ylim=[0,ymax*1.4], xlabel=r'$\lambda_R$')
    ax.tick_params(labelsize=6)
fig4.tight_layout()
fig4.savefig(f"{config['results_folder']}/Plots/{config['outfile_stem']}_mass_hist.pdf", bbox_inches='tight')
print("...Done")

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
######## Posterior parameter summary:
#  _corner.pdf          corner plot of all the model parameters (median and 16-84% range in the titles);
#  _gate.pdf            p(SR) against mass on a log scale with 68/95/99.7% bands, and the posterior of the
#                       number of SRs expected among the low mass galaxies;
#  Outputs/_parameter_summary.txt  table of the parameters and derived quantities.
# Masses are centred on the sample mean in the model, so the gate midpoint is M50 = mu + <log M*>.
print('Making the parameter summary...')
from scipy.stats import beta as beta_dist
par = [p for p in ('f0', 'phi0', 'phi1', 'gamma_age', 'lmax_FR') if p in cols] + ['mu', 'log_sigma', 'a_a_SR', 'a_b_SR', 'a_a_FR', 'b_a_FR', 'c_a_FR', 'd_a_FR', 'e_a_FR',
       'a_b_FR', 'b_b_FR', 'c_b_FR', 'd_b_FR', 'e_b_FR']
usetex = plt.rcParams['text.usetex']
labs = [p.replace('_', r'\_') if usetex else p for p in par]
fig5 = corner.corner(samples[par].values, labels=labs, show_titles=True, title_fmt='.3f',
                     quantiles=[0.16, 0.5, 0.84], title_kwargs=dict(fontsize=7), label_kwargs=dict(fontsize=8))
for ax in fig5.axes:
    ax.tick_params(labelsize=5)
fig5.savefig(f"{config['results_folder']}/Plots/{config['outfile_stem']}_corner.pdf", bbox_inches='tight')

# derived quantities:
M50 = samples['mu'].values + mean_log_m
width = np.exp(samples['log_sigma'].values)
def pct(x, q=(2.5, 16, 50, 84, 97.5)):
    return np.percentile(x, q)
lines = [f"Posterior summary for {config['outfile_stem']}  (N = {N_rows} galaxies, {len(samples)} draws)",
         f"Masses centred on <log M*> = {mean_log_m:.4f}; ages on <age> = {mean_age:.3f} Gyr", "",
         f"{'parameter':<12}{'mean':>9}{'sd':>8}{'2.5%':>9}{'16%':>9}{'50%':>9}{'84%':>9}{'97.5%':>9}"]
for p in par:
    v = samples[p].values
    lines.append(f"{p:<12}{v.mean():9.4f}{v.std():8.4f}" + ''.join(f'{x:9.4f}' for x in pct(v)))
gate_eq = ('  gate: p(SR) = f0(a) + (1 - f0(a)) / (1 + exp(-[(m - mu)/sigma + gamma_age*a])),  m = log M* - <log M*>, a = age - <age>\n'
           + ('        f0(a) = 1/(1 + exp(-(phi0 + phi1*a)))' if has_phi else ('        f0(a) = f0 (constant)' if 'f0' in cols else '        f0 = 0 (no floor)'))
           + ('' if age_gate else ';  gamma_age = 0 (no age term)'))
def floor_at(ac):
    return 1.0/(1.0 + np.exp(-(phi0_s + phi1_s*ac))) if has_phi else f0_s
age_list = [mean_age] + (gate_ages if age_gate else [])
lines += ["", "Derived (gate):", gate_eq]
for ag in age_list:
    ac = ag - mean_age
    fl = floor_at(ac)
    m50a = MU_s - g_s*SIG_s*ac + mean_log_m
    lines.append(f"  at age {ag:5.2f} Gyr:" + (f"  floor f0 = {np.median(fl):.2e} [{pct(fl)[0]:.2e}, {pct(fl)[4]:.2e}];" if has_f0 else '')
                 + f"  logistic midpoint M50 = {np.median(m50a):.3f} [{pct(m50a)[0]:.3f}, {pct(m50a)[4]:.3f}] (95%)")
if age_gate:
    dm = -g_s*SIG_s
    lines.append(f"  shift of the logistic midpoint with age: dM50/dage = -gamma_age*sigma = {np.median(dm):+.4f} [{pct(dm)[0]:+.4f}, {pct(dm)[4]:+.4f}] dex/Gyr")
lines += [f"  width sigma (dex)  {np.median(width):.3f}  [{pct(width)[0]:.3f}, {pct(width)[4]:.3f}] (95%)",
          "  p(SR) at fixed mass (median, 95% interval, 99.7th percentile):"]
mtest = [9.75, 10.0, 10.25, 10.5, 10.75, 11.0, 11.25]
for ag in age_list:
    lines.append(f"   age {ag:5.2f} Gyr:")
    for mt in mtest:
        ps = gate_d(mt - mean_log_m, ag - mean_age, all_draws)
        lines.append(f"    log M* = {mt:5.2f}:  {np.median(ps):.2e}  [{pct(ps)[0]:.2e}, {pct(ps)[4]:.2e}]   99.7%: {np.percentile(ps, 99.7):.2e}")

# expected number of SRs among the low mass galaxies (log M* < mlow): prior expectation from the gate
# alone (sum of p(SR)), and the posterior membership given each galaxy's lambda_R (sum of P(SR|lambda)):
mlow = 10.5
low = (log_m < mlow).values
lam_v = lambda_r.values; mc_v = (log_m - mean_log_m).values; ac_v = (age - mean_age).values
sel = np.random.choice(len(samples), size=min(1000, len(samples)), replace=False)
n_gate, n_memb = [], []
for j in sel:
    r = samples.iloc[j]
    w = gate_d(mc_v, ac_v, j)
    fs = beta_dist.pdf(lam_v, np.exp(r['a_a_SR']), np.exp(r['a_b_SR']))
    aF = np.exp(r['a_a_FR'] + r['b_a_FR']*ac_v + r['c_a_FR']*ac_v**2 + r['d_a_FR']*mc_v + r['e_a_FR']*mc_v**2)
    bF = np.exp(r['a_b_FR'] + r['b_b_FR']*ac_v + r['c_b_FR']*ac_v**2 + r['d_b_FR']*mc_v + r['e_b_FR']*mc_v**2)
    ff = beta_dist.pdf(lam_v / lmax_s[j], aF, bF) / lmax_s[j]
    memb = w*fs/(w*fs + (1-w)*ff)
    n_gate.append(w[low].sum()); n_memb.append(memb[low].sum())
n_gate, n_memb = np.array(n_gate), np.array(n_memb)
n_lowlam = int(np.sum(low & (lam_v < 0.15)))
lines += ["", f"Galaxies with log M* < {mlow}: {low.sum()}, of which {n_lowlam} have lambda_R < 0.15",
          f"  expected N(SR) from the gate (sum p(SR)):        median {np.median(n_gate):.3f}  95% [{pct(n_gate)[0]:.3f}, {pct(n_gate)[4]:.3f}]",
          f"  expected N(SR) given lambda (sum P(SR|lambda)):  median {np.median(n_memb):.3f}  95% [{pct(n_memb)[0]:.3f}, {pct(n_memb)[4]:.3f}]"]
summary = '\n'.join(lines)
print(summary)
with open(f"{config['results_folder']}/Outputs/{config['outfile_stem']}_parameter_summary.txt", 'w') as f:
    f.write(summary + '\n')

# gate figure:
fig6, axs6 = plt.subplots(ncols=2, figsize=(9, 3.5))
mg = np.linspace(9.5, 11.8, 300)
pg = gate_d(mg[None, :] - mean_log_m, 0.0, all_draws[:, None])
for lo, hi, a_ in ((0.15, 99.85, 0.15), (2.5, 97.5, 0.25), (16, 84, 0.4)):
    axs6[0].fill_between(mg, np.percentile(pg, lo, axis=0), np.percentile(pg, hi, axis=0), color='firebrick', alpha=a_, lw=0)
axs6[0].plot(mg, np.median(pg, axis=0), c='firebrick', label=f'mean age ({mean_age:.1f} Gyr)')
if age_gate:
    for ag, col in zip(gate_ages, ('tab:blue', 'k')):
        pa = gate_d(mg[None, :] - mean_log_m, ag - mean_age, all_draws[:, None])
        axs6[0].plot(mg, np.median(pa, axis=0), c=col, label=f'{ag:.0f} Gyr')
        axs6[0].plot(mg, np.percentile(pa, 2.5, axis=0), c=col, ls=':', lw=0.8)
        axs6[0].plot(mg, np.percentile(pa, 97.5, axis=0), c=col, ls=':', lw=0.8)
    axs6[0].legend(fontsize=7, loc='lower right')
axs6[0].set_yscale('log'); axs6[0].set_ylim(1e-8, 1.5)
axs6[0].axvline(mlow, c='k', ls=':')
axs6[0].set_xlabel(r'$\log_{10}(M_*/M_{\odot})$'); axs6[0].set_ylabel(r'$p(\mathrm{SR})$')
axs6[0].set_title('gate: median, 68/95/99.7' + (r'\%' if usetex else '%') + ' bands', fontsize=8)
axs6[1].hist(n_memb, bins=40, color='0.6', label=r'$\sum P(\mathrm{SR}|\lambda_R)$')
axs6[1].hist(n_gate, bins=40, histtype='step', color='firebrick', label=r'$\sum p(\mathrm{SR})$ (gate)')
axs6[1].set_xlabel(f'expected number of SRs with log M$_*$ < {mlow}')
axs6[1].legend(fontsize=7)
axs6[1].set_title(f'{low.sum()} galaxies, {n_lowlam} with ' + r'$\lambda_R<0.15$', fontsize=8)
for ax in axs6:
    ax.tick_params(which='both', axis='both', direction='in')
fig6.tight_layout()
fig6.savefig(f"{config['results_folder']}/Plots/{config['outfile_stem']}_gate.pdf", bbox_inches='tight')
print("...Done")

        
    

#If we're using the a/b parameterisation, make a lookup table of PSR and PFR

if config['make_lookup_table']:
    # Make some helper functions for predicting things at any mass/lambda_r
    from scipy.special import betainc
    from tqdm import tqdm
    def get_beta_loc(mass, SR_or_FR):
        if SR_or_FR == 'SR':
            linear_combination = samples.c_SR + samples.d_SR * mass + samples.e_SR * mass**2 
        else:
            linear_combination = samples.c_FR + samples.d_FR * mass + samples.e_FR * mass**2 
        return linear_combination

    def get_beta_variance(mass, SR_or_FR):
        if SR_or_FR == 'SR':
            return samples.intercept_SR + samples.m_SR * mass + samples.m_SR_2 * mass**2 
        else:
            return samples.intercept_FR + samples.m_FR * mass + samples.m_FR_2 * mass**2 


    def get_probability_from_mass(mass):

        return sigmoid(mass, samples.mu, np.exp(samples.log_sigma))

    def get_beta_distributions(mass, SR_or_FR):

        #lam = get_probability_from_mass(mass)
        a = np.exp(get_beta_loc(mass, SR_or_FR))
        b = np.exp(get_beta_variance(mass, SR_or_FR))

        return stats.beta(a=a, b=b)


    def plot_2d_map(ms, xs, SR_or_FR):

        probability_density = np.zeros((len(ms), len(xs)))


        for i, m in enumerate(tqdm(ms)):
            for j, x in enumerate(xs):
                betas = get_beta_distributions(m, SR_or_FR)
                mixture_prob = get_probability_from_mass(m)
                if SR_or_FR == 'SR':
                    probability_density[i, j] = (mixture_prob * betas.pdf(x)).mean()
                else:
                    probability_density[i, j] = ((1 - mixture_prob) * betas.pdf(x)).mean()
        return probability_density



    N_masses = config['N_masses']
    N_lambdas = config['N_lambdas']

    ms = np.linspace(9.5, 12, N_masses) 
    xs = np.linspace(0.0, 1.0, N_lambdas) 

    # Get the probability density of the SRs and FRs
    p_SR = plot_2d_map(ms - log_m.mean(), xs, SR_or_FR='SR')
    p_FR = plot_2d_map(ms - log_m.mean(), xs, SR_or_FR='FR')

    # Sometimes the very far corners can be inf. Turn these to 0
    p_SR[~np.isfinite(p_SR)] = 0.0
    p_FR[~np.isfinite(p_FR)] = 0.0

    mass_norm = np.zeros_like(ms)
    for i in range(len(ms)): 
        mass_norm[i] = np.trapz(y=p_FR[i, :] + p_SR[i, :], x=xs)  

    # Save the lookup-table
    mms, xxs = np.meshgrid(ms, xs)
    from astropy.io import fits 
    hdu = fits.PrimaryHDU()
    hdu_masses = fits.ImageHDU(mms.T, name='LogMass_values')
    hdu_lamdas = fits.ImageHDU(xxs.T, name='Lamda_values')
    hdu_prob_SR = fits.ImageHDU(p_SR/mass_norm[:, None], name='P_SR_MASS_NORMALISED')
    hdu_prob_FR = fits.ImageHDU(p_FR/mass_norm[:, None], name='P_FR_MASS_NORMALISED')
    hdulist = fits.HDUList([hdu, hdu_masses, hdu_lamdas, hdu_prob_SR, hdu_prob_FR])
    hdulist.writeto(f"{config['results_folder']}/Outputs/{config['outfile_stem']}_pSR_p_FR_lookup_table_{N_masses}_mass_{N_lambdas}_lambda.fits", overwrite=True)


# # ms = np.linspace(9.5, 12, 100)
# # xs = np.linspace(0.0, 1.0, 100)

# # p_SR = plot_2d_map(ms - log_m.mean(), xs, SR_or_FR='SR')
# # p_FR = plot_2d_map(ms - log_m.mean(), xs, SR_or_FR='FR')


# # p_SR[~np.isfinite(p_SR)] = 0.0
# # p_FR[~np.isfinite(p_FR)] = 0.0

# # fig, ax = plt.subplots()
# # ax.scatter(log_m, X, s=5, alpha=1,  color='0.2', zorder=10)
# # CS = ax.contour(ms, xs, (p_SR/p_FR).T, colors='k', levels=[0.1, 1, 10, 50, 90, 110, 150])
# # ax.contour(ms, xs, (p_SR/p_FR).T, colors='firebrick', levels=[1], linewidths=3.0)
# # contours = ax.contourf(ms, xs, (p_SR/p_FR).T, cmap='Oranges', levels=CS.levels)  
# # fig.colorbar(contours, ax=ax, label=r'$p_{\mathrm{SR}}/p_{\mathrm{FR}}$')
# # ax.set_xlabel(r'$\log_{10}(M_*/M_{\odot})$')
# # ax.set_ylabel(r'$\lambda_R$')
# # fig.savefig('Different_parameterisation/p_SR_over_p_FR.pdf', bbox_inches='tight')



# # def plot_mass_histogram_with_fit(X, mass_lower, mass_upper):

# #     fig, ax = plt.subplots()

# #     mask = (log_m > mass_lower) & (log_m < mass_upper)
# #     average_mass = (mass_upper + mass_lower)/2.0
# #     average_mass_rescaled = average_mass - log_m.mean()

# #     ax.hist(X[mask], bins='fd', density=True)

# #     fraction = sigmoid(average_mass_rescaled, df['mu'].mean(), np.exp(df['log_sigma']).mean())
# #     zz = np.linspace(0.0, 1.0, 1000)

# #     a = get_beta_loc(average_mass_rescaled, 'FR').mean()
# #     b = get_beta_variance(average_mass_rescaled, 'FR').mean()
# #     FR = stats.beta(a=a, b=b)

# #     a = get_beta_loc(average_mass_rescaled, 'SR').mean()
# #     b = get_beta_variance(average_mass_rescaled, 'SR').mean()
# #     SR = stats.beta(a=a, b=b)

# #     ax.plot(zz, (1 - fraction) * FR.pdf(zz), c='dodgerblue')
# #     ax.plot(zz, fraction * SR.pdf(zz), c='crimson')
# #     ax.plot(zz, (1 - fraction) * FR.pdf(zz) + fraction * SR.pdf(zz), c='k')

# #     return fig

# # # # fig5, ax5 = plt.subplots()
# # # # SR_prob = 1 - sigmoid(log_m - log_m.mean(), df['mu'].mean(), df['sigma'].mean())
# # # # ax5.scatter(log_m, X, c='None', edgecolors='k', linewidth=3.0)
# # # # im = ax5.scatter(log_m, X, c=SR_prob.values, edgecolors='None', cmap='RdYlBu', vmin=0, vmax=1)
# # # # fig5.colorbar(im, label=r"P(SR)")
# # # # ax5.set_ylabel(r'$\lambda_r$') 
# # # # ax5.set_xlabel(r'M*')
# # # # ax5.set_yscale('log')
# # # # fig5.savefig('Plots/RealData/M_lamda_scatter.pdf', bbox_inches='tight')

# # # # fig6, ax6 = plt.subplots()
# # # # SR_prob = best_SR_beta.pdf(X)
# # # # ax6.scatter(log_m, X, c='None', edgecolors='k', linewidth=3.0)
# # # # im = ax6.scatter(log_m, X, c=SR_prob, edgecolors='None', cmap='RdYlBu', vmin=0, vmax=1)
# # # # ax6.set_ylabel(r'$\lambda_r$') 
# # # # ax6.set_xlabel(r'M*')
# # # # ax6.set_yscale('log')
# # # # fig6.colorbar(im, label=r"P(drawn from SR beta dist)")
# # # # fig6.savefig('Plots/RealData/M_lamda_scatter2.pdf', bbox_inches='tight')


# plt.close('all')
# plt.style.use('default')
# fig4 = corner.corner(samples.loc[:, labels], labels=labels, show_titles=True) 
# fig4.savefig('Plots/RealData/corner.pdf', bbox_inches='tight')
# plt.close('all')
