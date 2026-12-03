"""Descriptive RMS reliability comparison on shared participants and eligible sets."""
from pathlib import Path
import numpy as np
import pandas as pd
import QIF_STUDY1_M_NORMALISED_RMS as m_rms

def compare_normalisations(stats_path):
    base=Path(stats_path)/'emg_reliability'
    rows=[]
    for component in ('LEVELS','DRIFT'):
        metrics=(['Average Extension','Max 0.2s'] if component=='LEVELS' else
                 ['Δ10 (Mean)','ΔHalf (Mean)','Δ10 (Max0.2s)','ΔHalf (Max0.2s)'])
        label=f'qif_emg_rms_normalised_{component.lower()}'
        raw=pd.read_csv(base/label/f'{label}_features_long.csv')
        raw=raw[raw.variable.eq('MVDC Max Bipolar') & raw.metric.isin(metrics)].copy()
        raw['Set']=pd.to_numeric(raw.set_id)
        mw=m_rms.load_exports(Path(stats_path).parent.parent,'FIRST')
        mvdc=raw.pivot_table(index=['visit','name_code','Set'],columns='metric',values='value').reset_index()
        mvdc=mvdc.rename(columns={metric:f'M_WAVE_MVDC Bipolar - {metric}' for metric in metrics})
        selected=mw[['visit','name_code','Set','sex']+[f'M_WAVE_FIRST Bipolar - {metric}' for metric in metrics]]
        joint=mvdc.merge(selected,on=['visit','name_code','Set'],how='inner',validate='one_to_one')
        for metric in metrics:
            a=f'M_WAVE_MVDC Bipolar - {metric}';b=f'M_WAVE_FIRST Bipolar - {metric}'
            valid=np.isfinite(joint[a]) & np.isfinite(joint[b])
            joint.loc[~valid,[a,b]]=np.nan
        def summarise(phase,label):
            long=m_rms.build_features(joint,phase,component,'Bipolar')
            stats,_=m_rms.analyse(long,n_boot=0)
            stats=stats[stats.view.eq('aligned')].copy()
            stats['position']=stats.feature.str.split(' | ',regex=False).str[1]
            fields=['n','icc_mixed_absolute_single','cv_pct','candidate_tier']
            return stats[['metric','position']+fields].rename(columns={c:f'{label}_{c}' for c in fields})
        table=summarise('MVDC','MVDC').merge(summarise('FIRST','Mwave'),on=['metric','position'],validate='one_to_one')
        table['component']=component
        rows.append(table)
    result=pd.concat(rows,ignore_index=True)
    output=base/'normalisation_comparison';output.mkdir(exist_ok=True)
    result.to_csv(output/'matched_comparison.csv',index=False)
    return result
