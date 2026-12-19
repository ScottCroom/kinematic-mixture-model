import numpy as np 
import matplotlib.pyplot as plt 
#import pandas_tools as P   
import scipy.stats as stats
from astropy.table import Table
import corner
# import changed from pystan to stan in newver versions of pystan - I know, its annoying!
#import stan
# now try this using cmdstan, which seems to be more complete, better
# documented and easier to use:
from cmdstanpy import CmdStanModel
import pandas as pd
import yaml
import os
import argparse

"""
Run a mixture model on some input mass, age, lambda_r data using the provided Stan files.  Based on 
code by Sam Vaughan that did just mass-lambda. 
"""

parser = argparse.ArgumentParser(description='Fit a mixture model to some data')
parser.add_argument("config_filename", help='location of the config file')

args = parser.parse_args()
config_filename = args.config_filename

with open(config_filename, "r") as f:
    config = yaml.safe_load(f)

data_filename = config['data_filename']
lambda_r_column_name = config['lambda_r_column_name']
mass_column_name = config['mass_column_name']
age_column_name = config['age_column_name']

### Make the output folders
if not os.path.exists(f"{config['results_folder']}"):
    os.makedirs(f"{config['results_folder']}")
if not os.path.exists(f"{config['results_folder']}/Outputs"):
    os.makedirs(f"{config['results_folder']}/Outputs")
if not os.path.exists(f"{config['results_folder']}/Chains"):
    os.makedirs(f"{config['results_folder']}/Chains")
if not os.path.exists(f"{config['results_folder']}/Plots"):
    os.makedirs(f"{config['results_folder']}/Plots")

### Load the data.  This used to use pandas_tools, but that does
# not seem to work any more.  <aybe the function has been removed from
# later versions of pandas_tools.  Better to use standard fits and pandas
# routines.  Note that using the Table objects in astropy is better for
# this as converting using pandas can result in bigendian vs littlendian issues.
#data_df = P.load_FITS_table_in_pandas(data_filename)
table_data = Table.read(data_filename, format='fits')
data_df = table_data.to_pandas()

print(data_df)

# Apply the selection mask
data_df = data_df[eval(config['mask'])]
N_rows = len(data_df)
print(f"After applying the given mask, we have {N_rows} rows of data")

if config['subsample']:
    data_df = data_df.sample(config['n_samples'])
    N_rows = len(data_df)
    print(f"After subsampling, we have {N_rows} rows of data")
    print(f"Saving subsample to {config['results_folder']}/Outputs/subsample.csv")
    data_df.to_csv(f"{config['results_folder']}/Outputs/subsample.csv", index=False)

# Get the columns
lambda_r = data_df[lambda_r_column_name]
log_m = data_df[mass_column_name]
age = 10**(data_df[age_column_name]-9.0)  # note that we use linear age in Gyr, but the table has log(age)

print(age)


## Initial guesses from the config file
def get_init_values():
    print(config['init_values'])
    return config['init_values']
# labels = ['B_FR', 'B_SR', 'c_FR', 'c_SR', 'd_FR', 'd_SR', 'mu', 'sigma']


# Put the data into a dictionary for stan.  Note that the mean mass (in log) is subtracted from
# the mass here.  Need to make sure this is propagated through all the other parts of the analysis.
# we will also do this for age.
#data=dict(N=N_rows, lambda_r=lambda_r.values, mass=(log_m - np.mean(log_m)).values)
data=dict(N=N_rows, lambda_r=lambda_r.values, mass=(log_m - np.mean(log_m)).values, age=(age - np.mean(age)).values)

# Compile the model
stanfile = config['stan_model_file']
model = CmdStanModel(stan_file=stanfile)
print('Stan model compiled!')

# Sample from the posterior
#fit = model.sample(data=data,chains=config['chains'], iter_sampling=config['iterations'],inits=get_init_values)
print(get_init_values())
#fit = model.sample(data=data)
fit = model.sample(data=data,inits=get_init_values(),chains=config['chains'],iter_sampling=config['iterations'])
print('Done sampling!')

# example:
#posterior = stan.build(schools_code, data=schools_data, random_seed=1)

# show the summary stats:
print(fit.summary())

# save stan chains to csv (note that this is in the stan csv format, may be non-standard)
fit.save_csvfiles()

# convert chains to pandas data frame, then save as a simple file:
samples = fit.draws_pd()
samples.to_csv(f"{config['results_folder']}/Chains/{config['outfile_stem']}_samples.csv")


#print("Checking all diagnostic parameters. This may take a while...")
# Don't check on our predicted quantities- these sometimes give a n_eff of nan
#diagnostics = stan.check_hmc_diagnostics(fit, pars=fit.model_pars[:-2])
#print(f"\t...Done: {diagnostics}")

### Save the chain
#samples = fit.to_dataframe()
#samples.to_csv(f"{config['results_folder']}/Chains/{config['outfile_stem']}_samples.csv")
