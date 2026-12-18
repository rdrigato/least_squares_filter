### This file contains replication materials for the note. For a more user-friendly set of codes, see filter_example.ipynb
# %% import packages
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import pickle
from scipy.linalg import cho_factor, cho_solve
import pandas as pd

# %% setup

T_obs = 100
T = 300
het_factor = 5


# %% load irfs

with open('irfs.pkl', 'rb') as handle:
    res = pickle.load(handle)

irf = res['irf']

variables = list(irf.keys())
shocks = list(irf[variables[0]].keys())

I = len(variables)
J = len(shocks)

shock_names = {
    'eps_C': 'Consumption',
    'eps_I': 'Investment',
    'eps_G': 'Government cons.',
    'eps_Z': 'TFP',
    'eps_p': 'Price markup',
    'eps_w': 'Wage markup',
    'eps_i': 'Monetary'
}

sig = {s: 1 for s in shocks}
sig_meas = {v: 0.1 for v in variables}

# %% functions

@njit
def simulate_path(T_sim, irfs_stacked, shock_paths_stacked):
    path = np.zeros(T_sim)
    T = irfs_stacked.shape[0]

    for t in range(T_sim):
        for i in range(irfs_stacked.shape[1]):
            path[t] += np.sum(irfs_stacked[::-1, i] * shock_paths_stacked[t: t + T, i])

    return path


def simulate(irf, T_sim, sig=None, sig_meas=None, seed=None, df=None, het=False):
    if seed is not None:
        np.random.seed(seed)
    if sig is None:
        sig = {s: 1 for s in shocks}
    if df is None:
        shock_paths = {s: sig[s] * np.random.randn(T_sim + T - 1) for s in sig}
    else:
        shock_paths = {s: (sig[s] / np.sqrt(df / (df - 2))) * np.random.standard_t(df, T_sim + T - 1) for s in sig}

    # add heteroskedastic shocks
    if het:
        shock_paths['eps_I'][-T_sim // 2:] *= het_factor

    paths = {}

    for v in variables:
        irfs_stacked = np.column_stack([irf[v][s] for s in sig])
        shock_paths_stacked = np.column_stack([shock_paths[s] for s in sig])
        paths[v] = simulate_path(T_sim, irfs_stacked, shock_paths_stacked)

    if sig_meas is not None:
        for v in variables:
            paths[v] = paths[v] + sig_meas[v] * np.random.randn(len(paths[v]))

    paths.update({s: shock_paths[s][-T_sim:] for s in sig})

    return paths


def build_X():
    X = {i: {j: np.zeros((T_obs, T_obs + T - 1)) for j in sig} for i in variables}

    for i in variables:
        for j in sig:
            x_flipped = np.flip(irf[i][j])
            Xij = np.zeros((T_obs, T_obs + T - 1))

            for t in range(T_obs):
                Xij[t, t: t + T] = x_flipped
            
            X[i][j] = Xij

    X_stacked = np.block([[X[i][j] for j in sig] for i in variables])

    return X_stacked


def filter(data, sig=None, sig_meas=None, compute_cond=False, het=False, missing=False):
    if sig is None:
        sig = {s: 1 for s in shocks}
    sig_dict = {s: sig[s] * np.ones(T + T_obs - 1) for s in shocks}
    if het:
        sig_dict['eps_I'][-T_obs // 2:] *= het_factor
    sig_stacked = np.concatenate([sig_dict[s] for s in shocks])

    if sig_meas is None:
        sig_meas = {v: 0 for v in variables}
    sig_meas_dict = {v: sig_meas[v] * np.ones(T_obs) for v in variables}
    sig_meas_stacked = np.concatenate([sig_meas_dict[v] for v in variables])

    if missing:
        data_stack = {i: data[i].copy() for i in variables}
        data_stack['dinv_data'][-50:] = np.nan
    else:
        data_stack = data

    X_stacked = build_X()

    y_stacked = np.concatenate([data_stack[i] for i in variables])

    keep = np.where(~np.isnan(y_stacked))[0]

    y_stacked = y_stacked[keep]
    X_stacked = X_stacked[keep, :]
    sig_meas_stacked = sig_meas_stacked[keep]

    Sig_XT = (sig_stacked[:, np.newaxis] ** 2) * X_stacked.T
    X_Sig_XT = X_stacked @ Sig_XT

    # slower alternative: simply solve the system
    # e_stacked = Sig_XT @ np.linalg.solve(X_Sig_XT, y_stacked)

    # faster: use Cholesky factorization
    F = cho_factor(X_Sig_XT + np.diag(sig_meas_stacked ** 2))
    e_stacked = Sig_XT @ cho_solve(F, y_stacked)

    e = {s: e_stacked[k * (T + T_obs - 1): (k + 1) * (T + T_obs - 1)][T - 1:] for k, s in enumerate(sig)}

    if compute_cond:
        cond = np.linalg.cond(X_Sig_XT + np.diag(sig_meas_stacked ** 2))
        return e, cond

    return e


def plot_filtered_shock(data, e):
    fig, axs = plt.subplots(nrows=3, ncols=3, figsize=(0.9 * 15, 0.9 * 10))
    for ax, s in zip(axs.flatten(), sig):
        ax.plot(data[s])
        ax.plot(e[s], ls='--')
        ax.set_title(shock_names[s])
    fig.legend(['Simulated', 'Filtered'], frameon=False, loc=1, bbox_to_anchor=(0.5, 0.3))
    for i in range(J, len(axs.flatten())):
        ax = axs.flatten()[i]
        fig.delaxes(ax=ax)
    plt.tight_layout(pad=0.1)
    plt.show()


def compute_stats(nsamples, sig=None, sig_meas=None, seed=None, df=None, het=False, missing=False):
    if seed is not None:
        np.random.seed(seed)
    
    corr = {s: np.zeros(nsamples) for s in shock_names}
    rmse = {s: np.zeros(nsamples) for s in shock_names}

    for i in range(nsamples):
        data = simulate(irf, T_obs, sig=sig, sig_meas=sig_meas, df=df, het=het)
        e = filter(data, sig=sig, sig_meas=sig_meas, het=het, missing=missing)

        for s in shock_names:
            corr[s][i] = np.corrcoef(data[s], e[s])[0, 1]
            rmse[s][i] = np.sqrt(np.mean((data[s] - e[s]) ** 2))
    
    return corr, rmse


# %% simulate data

data = simulate(irf, T_obs, sig, seed=0)
data_meas = simulate(irf, T_obs, sig, sig_meas, seed=0)

# %% filter shocks

e, cond = filter(data, compute_cond=True)
plot_filtered_shock(data, e)

# %% with measurement error

e_meas, cond_meas = filter(data_meas, sig_meas=sig_meas, compute_cond=True)
plot_filtered_shock(data_meas, e_meas)


# %% add missing observations

e_missing, cond_missing = filter(data, missing=True, compute_cond=True)
plot_filtered_shock(data, e_missing)


# %% with heteroskedasticity

data_het = simulate(irf, T_obs, sig, seed=0, het=True)
e_het, cond_het = filter(data_het, het=True, compute_cond=True)

plot_filtered_shock(data_het, e_het)


# %% non gaussian shocks

data_fat_tails = simulate(irf, T_obs, sig, seed=0, df=4)
e_fat_tails, cond_fat = filter(data_fat_tails, compute_cond=True)

plot_filtered_shock(data_fat_tails, e_fat_tails)

# %% monte carlo

cases = {
    'base': {},
    'meas': {'sig_meas': sig_meas},
    'missing': {'missing': True},
    'het': {'het': True},
    'fat_tail': {'df': 4},
}

nsamples = 500

df_corr = pd.DataFrame()
df_rmse = pd.DataFrame()

for case, kwargs in cases.items():
    corr, rmse = compute_stats(nsamples=nsamples, seed=0, **kwargs)
    df_corr[case] = {shock_names[s]: np.mean(corr[s]) for s in shocks}
    df_rmse[case] = {shock_names[s]: np.mean(rmse[s]) for s in shocks}


# %% print results

print('Condition numbers')
print(f'Baseline: {cond:.1f}')
print(f'With measurement error: {cond_meas:.1f}')
print(f'With missing observations: {cond_missing:.1f}')
print(f'With heteroskedastic shocks: {cond_het:.1f}')
print(f'Fat-tailed shocks: {cond_fat:.1f}\n')

print('Correlations')
print(df_corr.round(2))
print()
print('RMSE')
print(df_rmse.round(2))

# %%
