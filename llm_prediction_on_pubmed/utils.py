import pandas as pd 

def drug_biologics_nct_ids(intervention_path):
    '''NCT IDs from the CTTI interventions.txt rows whose intervention type is Drug or Biological (one per row).'''
    df = pd.read_csv(intervention_path, sep='|')
    df = df[['nct_id','intervention_type']]
    type_list = ['drug','biological']
    df = df[df['intervention_type'].str.lower().isin(type_list)]
    
    return df['nct_id'].tolist()
