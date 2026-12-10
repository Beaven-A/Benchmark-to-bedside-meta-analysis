"""Benchmark to Bedside: meta-analysis of the generalisation gap in deep-learning glioma segmentation.

This single script reproduces every meta-analysis result in the manuscript and supplementary material
(Tables 2-3, Figures 5-6, Supplementary Tables S5-S7 and Figure S1).

Usage (run from this folder):
  python run_meta_analysis.py                    # primary analysis            -> results/
  python run_meta_analysis.py --consensus-only   # 'full checklists only'       -> results_consensus_only/
  python run_meta_analysis.py --selftest         # check the engine against published metafor results

Input: meta_analysis_data.xlsx (one file; see its README sheet)
  Tier2_rows          paired internal/external results, one row per study x model x external cohort
  RoB_overall         overall risk-of-bias rating per study
  Excluded_E12        studies removed by protocol amendment E12 (journal articles only)
  Analysis_decisions  studies removed as not genuine external / kept for sensitivity only
  Parameters          parameter counts for the model-size meta-regression

Methods
Effect size: within-study difference  d = external - internal  (same model; Dice as proportion, HD95 in mm).
  Negative d for Dice = performance drop on the external cohort.
  Variance: internal and external test sets are different patients (independent samples):
     var(d) = SD_ext^2 / n_ext + SD_int^2 / n_int ;  a 95% CI is converted to SE = width / 3.92.
  Missing SD: imputed with the median reported SD for that metric/region (flagged; sensitivity analysis without imputation).
Primary analysis: one effect per study (primary model; several external cohorts combined as a composite with an assumed
  within-study correlation rho = 0.5), random-effects REML with Knapp-Hartung (HKSJ) CIs, 95% prediction interval.
  Cohort type "Cross-BraTS version" is pooled separately, not as external validation.
Meta-regression (univariable, pre-specified): architecture family, log10 parameters, adaptation, cohort type, BraTS training
  version, BraTS-Africa vs other. Row level, weights 1/(v + tau^2) from REML, cluster-robust (CR1) SEs by study,
  t-distribution with (studies - p) df.
Sensitivity: rho 0 / 0.8; reported-SD rows only; zero-shot only; excluding high risk of bias; leave-one-out; all rows with
  cluster-robust SE; fixed-effect model.
Small-study effects: funnel plot + Egger regression test (study level), in three versions: fixed-effect weights with a
  z-test; with a multiplicative dispersion term and a t-test (standard Egger); and a random-effects version.

Tested with Python 3.13 and the package versions in requirements.txt.
"""
import argparse, os, re, sys, math, json
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------- engine
def rma(y, v, X=None, method='REML', test='knha', cluster=None, maxit=200, tol=1e-10):
    """Random-effects meta-analysis / meta-regression. Returns dict. Mirrors metafor::rma defaults
    (REML via Fisher scoring, tau2 >= 0). test='knha' (Knapp-Hartung, t df=k-p) or 'z'.
    cluster: array of cluster labels -> cluster-robust CR1 SEs with t df = (#clusters - p)."""
    y = np.asarray(y, float); v = np.asarray(v, float); k = len(y)
    X = np.ones((k, 1)) if X is None else np.asarray(X, float)
    p = X.shape[1]

    def fit(t2):
        W = 1.0 / (v + t2)
        XtW = X.T * W
        cov = np.linalg.pinv(XtW @ X)
        b = cov @ (XtW @ y)
        return W, b, cov

    # fixed-effect quantities
    Wf, bf, _ = fit(0.0)
    res_f = y - X @ bf
    QE = float(np.sum(Wf * res_f ** 2))
    if method == 'FE' or k <= p:
        t2 = 0.0
    else:
        # DerSimonian-Laird start (general X)
        P = np.diag(Wf) - (Wf[:, None] * X) @ np.linalg.pinv((X.T * Wf) @ X) @ (X.T * Wf)
        t2 = max(0.0, (QE - (k - p)) / np.trace(P))
        if method == 'REML':
            for _ in range(maxit):
                W = 1.0 / (v + t2)
                P = np.diag(W) - (W[:, None] * X) @ np.linalg.pinv((X.T * W) @ X) @ (X.T * W)
                Py = P @ y
                score = 0.5 * (Py @ Py - np.trace(P))
                info = 0.5 * np.trace(P @ P)
                new = max(0.0, t2 + score / info)
                if abs(new - t2) < tol:
                    t2 = new; break
                t2 = new
    W, b, cov = fit(t2)
    e = y - X @ b
    if cluster is not None:
        cl = pd.Series(cluster).astype(str).values
        ids = np.unique(cl); m = len(ids)
        bread = cov
        meat = np.zeros((p, p))
        for c in ids:
            s = cl == c
            u = (X[s].T * W[s]) @ e[s]
            meat += np.outer(u, u)
        vb = bread @ meat @ bread * (m / (m - 1) if m > 1 else 1.0)
        df = max(m - p, 1)
        se = np.sqrt(np.diag(vb)); crit = stats.t.ppf(0.975, df); pval = 2 * stats.t.sf(np.abs(b / se), df)
        testlab = 'CR1 cluster-robust, t(%d)' % df
    elif test == 'knha' and k > p:
        s2 = float(np.sum(W * e ** 2) / (k - p))
        df = k - p
        se = np.sqrt(np.diag(cov) * s2); crit = stats.t.ppf(0.975, df); pval = 2 * stats.t.sf(np.abs(b / se), df)
        testlab = 'Knapp-Hartung, t(%d)' % df
    else:
        df = None
        se = np.sqrt(np.diag(cov)); crit = 1.959963984540054; pval = 2 * stats.norm.sf(np.abs(b / se))
        testlab = 'z'
    # heterogeneity
    I2 = None; H2 = None
    if p == 1 and k > 1:
        vt = (k - 1) * np.sum(Wf) / (np.sum(Wf) ** 2 - np.sum(Wf ** 2))  # typical within-study variance (Higgins & Thompson)
        I2 = 100 * t2 / (t2 + vt)
    QEp = float(stats.chi2.sf(QE, k - p)) if k > p else None
    out = dict(k=k, p=p, b=b, se=se, ci_lb=b - crit * se, ci_ub=b + crit * se, pval=pval, tau2=t2, tau=math.sqrt(t2),
               I2=I2, QE=QE, QEp=QEp, test=testlab, df=df)
    if p == 1 and k > 2:
        dfp = k - 2
        sp = math.sqrt(t2 + se[0] ** 2)
        tc = stats.t.ppf(0.975, dfp)
        out['pi_lb'], out['pi_ub'] = b[0] - tc * sp, b[0] + tc * sp
    return out


def selftest():
    """BCG vaccine data (Colditz 1994; metafor dat.bcg). Reference values from metafor::rma documentation."""
    tpos = np.array([4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27]); tneg = np.array([119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886])
    cpos = np.array([11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29]); cneg = np.array([128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825])
    ablat = np.array([44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33])
    yi = np.log((tpos / (tpos + tneg)) / (cpos / (cpos + cneg)))
    vi = 1 / tpos - 1 / (tpos + tneg) + 1 / cpos - 1 / (cpos + cneg)
    r = rma(yi, vi, test='z')
    r2 = rma(yi, vi, X=np.column_stack([np.ones(13), ablat]), test='z')
    rd = rma(yi, vi, method='DL', test='z')
    checks = [('RE estimate', r['b'][0], -0.7145), ('RE se', r['se'][0], 0.1798), ('RE tau2', r['tau2'], 0.3132), ('RE I2 %', r['I2'], 92.22),
              ('DL tau2', rd['tau2'], 0.3088), ('MR intercept', r2['b'][0], 0.2515), ('MR ablat', r2['b'][1], -0.0291), ('MR tau2', r2['tau2'], 0.0764)]
    ok = True
    for name, got, ref in checks:
        good = abs(got - ref) <= max(5e-4, 0.002 * abs(ref)) if 'I2' not in name else abs(got - ref) < 0.05
        ok &= good
        print('%-14s got %9.4f  metafor %9.4f  %s' % (name, got, ref, 'OK' if good else 'MISMATCH'))
    print('SELFTEST', 'PASSED' if ok else 'FAILED')
    return ok


# ---------------------------------------------------------------- data
REG = ['WT', 'TC', 'ET']
NUM = re.compile(r'-?\d+(?:\.\d+)?')


def num(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return np.nan
    if isinstance(x, (int, float)):
        return float(x)
    m = NUM.findall(str(x).replace(',', '.'))
    return float(m[0]) if m else np.nan


def spread(x):
    """'0.08' -> ('sd', 0.08);  '0.80-0.88' or '95% CI 0.80 to 0.88' -> ('ci', (0.80, 0.88))."""
    if x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() == '':
        return None
    s = str(x).replace('95%', '').replace(',', '.')
    v = [float(a) for a in NUM.findall(s)]
    v = [a for a in v if a != 95]
    if len(v) >= 2 and ('ci' in s.lower() or '-' in s or 'to' in s.lower()):
        return ('ci', (min(v[:2]), max(v[:2])))
    if v:
        return ('sd', abs(v[0]))
    return None


def load(workbook, sheet):
    df = pd.read_excel(workbook, sheet_name=sheet, dtype=object)
    df = df[df['Study ID'].notna()].copy()
    # Protocol amendment E12 (10 Nov 2026): drop studies listed in sheet 'Excluded_E12' (not journal articles)
    try:
        raw = pd.read_excel(workbook, sheet_name='Excluded_E12', header=None, dtype=object)
        hr = next(i for i in range(min(5, len(raw))) if str(raw.iat[i, 0]).strip() == 'Study ID')  # header row (sheet may have a banner line)
        ex = set(raw.iloc[hr + 1:, 0].dropna().astype(str))
    except Exception:
        ex = set()
    if ex:
        n0 = df['Study ID'].nunique()
        df = df[~df['Study ID'].astype(str).isin(ex)].copy()
        print('note: E12 removed %d of %d studies (sheet Excluded_E12)' % (n0 - df['Study ID'].nunique(), n0))
    return df


def brats_cat(s):
    ys = [int(y) for y in re.findall(r'20(1\d|2\d)', str(s))]
    ys = [2000 + y for y in ys]
    if not ys:
        return 'Not BraTS / unclear'
    y = max(ys)
    return 'BraTS <=2020' if y <= 2020 else ('BraTS 2021-2023' if y <= 2023 else 'BraTS 2024+')


def build_effects(df, params, metric='DSC', rho=0.5):
    """Row-level effects for each region. Returns long DataFrame."""
    recs, notes = [], []
    for _, r in df.iterrows():
        n_i, n_e = num(r.get('Internal n')), num(r.get('External n'))
        for reg in REG:
            if metric == 'DSC':
                mi, me = num(r.get('Int. DSC %s' % reg)), num(r.get('Ext. DSC %s' % reg))
                si, se_ = spread(r.get('Int. DSC SD/CI')), spread(r.get('Ext. DSC SD/CI'))
                if mi > 1.5 or me > 1.5:  # entered as percentage
                    notes.append('%s %s: Dice given in %% - converted' % (r['Study ID'], reg))
                    mi, me = (mi / 100 if mi > 1.5 else mi), (me / 100 if me > 1.5 else me)
                    si = (si[0], si[1] / 100) if si and si[0] == 'sd' and si[1] > 1.5 else si
                    se_ = (se_[0], se_[1] / 100) if se_ and se_[0] == 'sd' and se_[1] > 1.5 else se_
            else:
                mi, me = num(r.get('Int. HD95 %s' % reg)), num(r.get('Ext. HD95 %s' % reg))
                si = se_ = None
            if np.isnan(mi) or np.isnan(me):
                continue
            recs.append(dict(study=str(r['Study ID']), model=str(r.get('Model name') or ''), region=reg, metric=metric,
                             internal=mi, external=me, d=me - mi, n_int=n_i, n_ext=n_e, s_int=si, s_ext=se_,
                             cohort=str(r.get('External cohort') or ''),
                             cohort_type=str(r.get('Cohort type') or 'Unclear'), adaptation=str(r.get('Adaptation') or 'Unclear'),
                             arch=str(r.get('Architecture family') or 'Unclear'), brats=brats_cat(r.get('Training data (BraTS version / other)')),
                             primary=str(r.get('Primary model for study') or 'Yes'), params=params.get(str(r['Study ID']), np.nan),
                             median=str(r.get('Statistic reported (Mean/Median)') or '').lower().startswith('median')))
    E = pd.DataFrame(recs)
    if E.empty:
        return E, notes
    # SD handling (Dice only)
    for side in ('int', 'ext'):
        E['sd_%s' % side] = [s[1] if (s and s[0] == 'sd') else np.nan for s in E['s_%s' % side]]
        E['cise_%s' % side] = [(s[1][1] - s[1][0]) / 3.92 if (s and s[0] == 'ci') else np.nan for s in E['s_%s' % side]]
    E['imputed'] = False
    for reg in REG:
        for side in ('int', 'ext'):
            m = (E.region == reg)
            med = np.nanmedian(E.loc[m, 'sd_%s' % side]) if E.loc[m, 'sd_%s' % side].notna().any() else (0.15 if metric == 'DSC' else 10.0)
            miss = m & E['sd_%s' % side].isna() & E['cise_%s' % side].isna()
            E.loc[miss, 'sd_%s' % side] = med
            E.loc[miss, 'imputed'] = True
    var = []
    for _, r in E.iterrows():
        vi = r.cise_int ** 2 if not np.isnan(r.cise_int) else (r.sd_int ** 2 / r.n_int if r.n_int and r.n_int > 0 else np.nan)
        ve = r.cise_ext ** 2 if not np.isnan(r.cise_ext) else (r.sd_ext ** 2 / r.n_ext if r.n_ext and r.n_ext > 0 else np.nan)
        var.append(vi + ve)
    E['v'] = var
    dropped = E['v'].isna().sum()
    if dropped:
        notes.append('%d row-region effects without sample size (n) cannot be weighted and were excluded from pooling' % dropped)
    E = E[E['v'].notna() & (E['v'] > 0)].copy()
    E['external_like'] = ~E['cohort_type'].str.contains('Cross-BraTS', case=False)
    return E, notes


def aggregate(E, rho=0.5):
    """One composite effect per study (primary model rows; mean of cohorts, Borenstein composite variance)."""
    out = []
    for (study, reg), g in E.groupby(['study', 'region']):
        gp = g[g.primary.str.lower().str.startswith('y')]
        g = gp if len(gp) else g
        m = len(g)
        sd = np.sqrt(g.v.values)
        cov = rho * np.outer(sd, sd); np.fill_diagonal(cov, g.v.values)
        out.append(dict(study=study, region=reg, d=g.d.mean(), v=cov.sum() / m ** 2, n_effects=m,
                        internal=g.internal.mean(), external=g.external.mean(), imputed=bool(g.imputed.any()),
                        zero_shot=bool((g.adaptation == 'Zero-shot').all()), cohorts='; '.join(sorted(set(g.cohort)))))
    return pd.DataFrame(out)


def design(E, mod):
    """Return X (with intercept), column names, kept mask."""
    if mod == 'log10 parameters (M)':
        x = np.log10(pd.to_numeric(E.params, errors='coerce'))
        keep = x.notna().values
        return np.column_stack([np.ones(keep.sum()), x[keep].values]), ['intercept', 'log10 params'], keep
    col = {'Architecture family': 'arch', 'Adaptation': 'adaptation', 'Cohort type': 'cohort_type', 'BraTS training version': 'brats',
           'BraTS-Africa vs other external': 'africa'}[mod]
    s = E[col].astype(str)
    keep = ~s.str.lower().isin(['unclear', 'nan', '', 'none'])
    s = s[keep]
    levels = s.value_counts().index.tolist()
    ref = levels[0]
    X = [np.ones(keep.sum())] + [(s == l).astype(float).values for l in levels[1:]]
    return np.column_stack(X), ['intercept (%s)' % ref] + [l + ' vs ' + ref for l in levels[1:]], keep.values


def egger(S):
    se = np.sqrt(S.v.values)
    if len(S) < 10:
        return None
    X = np.column_stack([np.ones(len(S)), se])
    r = rma(S.d.values, S.v.values, X=X, method='FE', test='z')        # fixed-effect weights, z-test
    rm = rma(S.d.values, S.v.values, X=X, method='FE', test='knha')    # multiplicative dispersion, t-test (standard Egger)
    rr = rma(S.d.values, S.v.values, X=X, method='REML', test='z')     # random-effects version (metafor regtest default)
    return dict(slope=r['b'][1], p=r['pval'][1], slope_md=rm['b'][1], p_md=rm['pval'][1], slope_re=rr['b'][1], p_re=rr['pval'][1])


# ---------------------------------------------------------------- plots
def forest(S, res, title, path, xlabel):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    S = S.sort_values('d').reset_index(drop=True)
    k = len(S)
    h = max(4, 0.28 * k + 2)
    fig, ax = plt.subplots(figsize=(8.5, h))
    se = np.sqrt(S.v)
    w = 1 / (S.v + res['tau2']); w = 100 * w / w.sum()
    ys = np.arange(k, 0, -1) + 1
    for i, r in S.iterrows():
        ax.plot([r.d - 1.96 * se[i], r.d + 1.96 * se[i]], [ys[i]] * 2, color='#444444', lw=1)
        ax.scatter(r.d, ys[i], s=12 + 2.5 * w[i], marker='s', color='#1F4E78', zorder=3)
        ax.text(1.02, ys[i], '%s%s' % (r.study, ' *' if r.imputed else ''), transform=ax.get_yaxis_transform(), va='center', fontsize=7)
    b, lo, hi = res['b'][0], res['ci_lb'][0], res['ci_ub'][0]
    ax.fill([lo, b, hi, b], [1, 1.35, 1, 0.65], color='#C00000', zorder=4)
    if 'pi_lb' in res:
        ax.plot([res['pi_lb'], res['pi_ub']], [0.3, 0.3], color='#C00000', lw=2, alpha=0.5)
    ax.axvline(0, color='black', lw=0.8, ls='--')
    ax.set_yticks([]); ax.set_ylim(0, k + 2)
    ax.set_xlabel(xlabel)
    ax.set_title('%s\nPooled %.3f (95%% CI %.3f to %.3f); tau=%.3f; I2=%.0f%%; k=%d studies' %
                 (title, b, lo, hi, res['tau'], res['I2'] or 0, k), fontsize=9)
    fig.text(0.01, 0.005, 'Squares: study composite effect (size ~ weight). Diamond: REML pooled estimate (Knapp-Hartung CI). '
             'Line under diamond: 95% prediction interval. * = SD imputed.', fontsize=6.5)
    fig.tight_layout(rect=(0, 0.02, 0.88, 1))
    fig.savefig(path, dpi=300); plt.close(fig)


def funnel(S, res, path, xlabel):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    se = np.sqrt(S.v)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(S.d, se, s=14, color='#1F4E78')
    b = res['b'][0]; sm = np.linspace(0, se.max() * 1.05, 50)
    ax.plot(b - 1.96 * sm, sm, 'k--', lw=0.8); ax.plot(b + 1.96 * sm, sm, 'k--', lw=0.8); ax.axvline(b, color='#C00000', lw=1)
    ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.set_ylabel('Standard error')
    fig.tight_layout(); fig.savefig(path, dpi=300); plt.close(fig)


# ---------------------------------------------------------------- main
def row(label, region, r, extra=''):
    return dict(analysis=label, region=region, k=r['k'], estimate=r['b'][0], se=r['se'][0], ci_lb=r['ci_lb'][0], ci_ub=r['ci_ub'][0],
                p=r['pval'][0], pi_lb=r.get('pi_lb', np.nan), pi_ub=r.get('pi_ub', np.nan), tau2=r['tau2'], I2=r['I2'], Q=r['QE'], Q_p=r['QEp'],
                method=r['test'], note=extra)


def load_decisions(path):
    """Analysis decisions (Analysis/analysis_decisions.csv): 'Not genuine external' -> study dropped from all analyses;
    'Sensitivity only' -> left out of primary and other analyses, added back in one sensitivity row."""
    d = pd.read_excel(path, sheet_name='Analysis_decisions', dtype=str)
    dec = d['Decision'].str.strip().str.lower()
    return set(d.loc[dec == 'not genuine external', 'Study ID']), set(d.loc[dec == 'sensitivity only', 'Study ID'])



# ---------------------------------------------------------------- input
def build_input(path, consensus_only=False):
    """Read meta_analysis_data.xlsx. Returns (Tier 2 rows after amendment E12, parameter counts, risk-of-bias table)."""
    df = pd.read_excel(path, sheet_name='Tier2_rows', dtype=object)
    rob = pd.read_excel(path, sheet_name='RoB_overall', dtype=object)
    if consensus_only:
        df = df[df['Source'] == 'Tier2_Consensus']
        rob = rob[rob['Source'] == 'RoB_Consensus']
    info = ', '.join('%s %d' % (k, v) for k, v in df['Source'].value_counts().items())
    df = df[df['Study ID'].notna()].copy()
    ex = set(pd.read_excel(path, sheet_name='Excluded_E12', dtype=object)['Study ID'].dropna().astype(str))
    n0 = df['Study ID'].nunique()
    df = df[~df['Study ID'].astype(str).isin(ex)].copy()
    print('input rows: %s; E12 removed %d of %d studies' % (info, n0 - df['Study ID'].nunique(), n0))
    par = pd.read_excel(path, sheet_name='Parameters', dtype=object)
    params = {str(a): num(b) for a, b in zip(par['Study ID'], par['Parameters (M)'])}
    return df, params, rob


def run(args):
    os.makedirs(args.out, exist_ok=True)
    df, params, rob = build_input(args.data, args.consensus_only)
    notgen, sensonly = load_decisions(args.decisions)
    if notgen:
        n0 = df['Study ID'].nunique(); df = df[~df['Study ID'].astype(str).isin(notgen)].copy()
        print('note: analysis decisions removed %d studies as not genuine external (%s)' % (n0 - df['Study ID'].nunique(), ', '.join(sorted(notgen))))
    if sensonly:
        print('note: sensitivity-only studies (left out of primary): %s' % ', '.join(sorted(sensonly)))
    high = set(rob.loc[rob['Overall risk of bias'].astype(str).str.lower() == 'high', 'Study ID'].astype(str))
    log = []
    pooled, metareg, sens = [], [], []
    for metric in ('DSC', 'HD95'):
        E, notes = build_effects(df, params, metric)
        log += notes
        if E.empty:
            log.append('%s: no usable rows' % metric); continue
        E.to_csv(os.path.join(args.out, 'effects_rowlevel_%s.csv' % metric), index=False)
        E['africa'] = np.where(E.cohort_type.str.contains('Africa', case=False) | E.cohort.str.contains('Africa|SSA', case=False),
                               'BraTS-Africa/SSA', 'Other external')
        Ex_all = E[E.external_like]
        Ex = Ex_all[~Ex_all.study.isin(sensonly)]
        Ec = E[~E.external_like & ~E.study.isin(sensonly)]
        xl = 'Difference in Dice (external - internal)' if metric == 'DSC' else 'Difference in HD95, mm (external - internal)'
        for reg in REG:
            Er = Ex[Ex.region == reg]
            S = aggregate(Er, rho=0.5)
            if len(S) < 2:
                log.append('%s %s: fewer than 2 studies - not pooled' % (metric, reg)); continue
            res = rma(S.d, S.v)
            pooled.append(row('Primary (study composites, rho=0.5)', '%s %s' % (metric, reg), res))
            S.to_csv(os.path.join(args.out, 'effects_studylevel_%s_%s.csv' % (metric, reg)), index=False)
            forest(S, res, '%s %s: external vs internal' % (metric, reg), os.path.join(args.out, 'forest_%s_%s.png' % (metric, reg)), xl)
            funnel(S, res, os.path.join(args.out, 'funnel_%s_%s.png' % (metric, reg)), xl)
            eg = egger(S)
            if eg:
                sens.append(dict(analysis='Egger test (small-study effects)', region='%s %s' % (metric, reg), k=len(S),
                                 estimate=eg['slope'], p=eg['p'], note='slope on SE; p<0.10 suggests asymmetry'))
                sens.append(dict(analysis='Egger test, multiplicative dispersion (standard Egger)', region='%s %s' % (metric, reg), k=len(S),
                                 estimate=eg['slope_md'], p=eg['p_md'], note='allows for residual heterogeneity; t-test'))
                sens.append(dict(analysis='Egger test, random-effects', region='%s %s' % (metric, reg), k=len(S),
                                 estimate=eg['slope_re'], p=eg['p_re'], note='REML residual heterogeneity; z-test'))
            # sensitivity
            Sa = aggregate(Ex_all[Ex_all.region == reg], rho=0.5)
            if sensonly and len(Sa) > len(S):
                sens.append(row('Including sensitivity-only studies', '%s %s' % (metric, reg), rma(Sa.d, Sa.v),
                                'added back: %s' % ', '.join(sorted(set(Sa.study) - set(S.study)))))
            for rho in (0.0, 0.8):
                S2 = aggregate(Er, rho=rho)
                sens.append(row('rho = %.1f' % rho, '%s %s' % (metric, reg), rma(S2.d, S2.v)))
            Sr = aggregate(Er[~Er.imputed]) if (~Er.imputed).any() else pd.DataFrame()
            if len(Sr) >= 2:
                sens.append(row('Reported SD only (no imputation)', '%s %s' % (metric, reg), rma(Sr.d, Sr.v)))
            if Er['median'].any() and (~Er['median']).any():
                Sm = aggregate(Er[~Er['median']])
                if len(Sm) >= 2:
                    sens.append(row('Excluding median-reported rows', '%s %s' % (metric, reg), rma(Sm.d, Sm.v),
                                    '%d median rows removed' % int(Er['median'].sum())))
            Sz = aggregate(Er[Er.adaptation == 'Zero-shot'])
            if len(Sz) >= 2:
                sens.append(row('Zero-shot external evaluation only', '%s %s' % (metric, reg), rma(Sz.d, Sz.v)))
            if high:
                Sh = S[~S.study.isin(high)]
                if len(Sh) >= 2:
                    sens.append(row('Excluding high risk of bias', '%s %s' % (metric, reg), rma(Sh.d, Sh.v), '%d studies removed' % (len(S) - len(Sh))))
            sens.append(row('Fixed-effect (inverse variance)', '%s %s' % (metric, reg), rma(S.d, S.v, method='FE', test='z')))
            if len(Er.study.unique()) >= 3:
                sens.append(row('All rows, cluster-robust (CR1) by study', '%s %s' % (metric, reg),
                                rma(Er.d, Er.v, cluster=Er.study.values), '%d effects' % len(Er)))
            if len(S) >= 3:
                loo = [rma(S.d.drop(i), S.v.drop(i))['b'][0] for i in S.index]
                sens.append(dict(analysis='Leave-one-out (range of pooled estimate)', region='%s %s' % (metric, reg), k=len(S) - 1,
                                 estimate=float(np.mean(loo)), ci_lb=float(np.min(loo)), ci_ub=float(np.max(loo)),
                                 note='most influential study: %s' % S.study[int(np.argmax(np.abs(np.array(loo) - res['b'][0])))]))
            # meta-regression (row level, cluster-robust)
            if metric == 'DSC':
                for mod in ['Architecture family', 'log10 parameters (M)', 'Adaptation', 'Cohort type', 'BraTS training version',
                            'BraTS-Africa vs other external']:
                    X, names, keep = design(Er, mod)
                    sub = Er[keep]
                    if X.shape[1] < 2 or sub.study.nunique() < X.shape[1] + 2:
                        metareg.append(dict(moderator=mod, region=reg, term='(not estimable)', note='too few studies or one level only'))
                        continue
                    r0 = rma(sub.d, sub.v)
                    r1 = rma(sub.d, sub.v, X=X, cluster=sub.study.values)
                    R2 = max(0.0, (r0['tau2'] - r1['tau2']) / r0['tau2']) * 100 if r0['tau2'] > 0 else np.nan
                    for j, nm in enumerate(names):
                        metareg.append(dict(moderator=mod, region=reg, term=nm, estimate=r1['b'][j], se=r1['se'][j], ci_lb=r1['ci_lb'][j],
                                            ci_ub=r1['ci_ub'][j], p=r1['pval'][j], k_effects=len(sub), k_studies=sub.study.nunique(),
                                            tau2_residual=r1['tau2'], R2_percent=R2, method=r1['test']))
        # cross-BraTS-version (separate, not external)
        for reg in REG:
            Sc = aggregate(Ec[Ec.region == reg])
            if len(Sc) >= 2:
                pooled.append(row('Cross-BraTS version (separate analysis)', '%s %s' % (metric, reg), rma(Sc.d, Sc.v)))
    pd.DataFrame(pooled).to_csv(os.path.join(args.out, 'pooled_results.csv'), index=False)
    pd.DataFrame(metareg).to_csv(os.path.join(args.out, 'metaregression.csv'), index=False)
    pd.DataFrame(sens).to_csv(os.path.join(args.out, 'sensitivity.csv'), index=False)
    with open(os.path.join(args.out, 'results_summary.md'), 'w', encoding='utf-8') as fh:
        fh.write('# Meta-analysis results\n\nInput: `%s`%s\n\n## Pooled differences (external - internal)\n\n' % (os.path.basename(args.data), ' (Tier2_Consensus only)' if args.consensus_only else ''))
        fh.write('| Analysis | Outcome | k | Estimate | 95% CI | 95% PI | tau2 | I2 |\n|---|---|---|---|---|---|---|---|\n')
        for p in pooled:
            fh.write('| %s | %s | %d | %.3f | %.3f to %.3f | %.3f to %.3f | %.4f | %.0f%% |\n' % (
                p['analysis'], p['region'], p['k'], p['estimate'], p['ci_lb'], p['ci_ub'], p['pi_lb'], p['pi_ub'], p['tau2'], p['I2'] or 0))
        fh.write('\nDetails: `pooled_results.csv`, `metaregression.csv`, `sensitivity.csv`; plots `forest_*.png`, `funnel_*.png`.\n\n## Data notes\n\n')
        for n in log:
            fh.write('- %s\n' % n)
    print('pooled analyses:', len(pooled), '| meta-regression terms:', len(metareg), '| sensitivity rows:', len(sens))
    for n in log[:10]:
        print('note:', n)


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='Benchmark to Bedside meta-analysis.')
    ap.add_argument('--data', default=os.path.join(here, 'meta_analysis_data.xlsx'), help='input file (default: meta_analysis_data.xlsx)')
    ap.add_argument('--out', default=None, help='output folder (default: results/ or results_consensus_only/)')
    ap.add_argument('--consensus-only', dest='consensus_only', action='store_true',
                    help="use the Tier2_Consensus rows only (the 'full checklists only' sensitivity analysis)")
    ap.add_argument('--selftest', action='store_true', help='check the engine against published metafor results')
    a = ap.parse_args()
    a.decisions = a.data
    a.out = a.out or os.path.join(here, 'results_consensus_only' if a.consensus_only else 'results')
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    run(a)
