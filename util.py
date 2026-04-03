import re
import math
from typing import List, Dict
import pandas as pd



def NDCG_at_K(data_frame, k=1):
    group_tops = data_frame.groupby('s_id')
    cnt = 0
    dcg_sum = 0
    for s_id, group in group_tops:
        rank = 0
        for index, row in group.head(k).iterrows():
            rank += 1
            if row['label'] == 1:
                dcg_sum += math.log(2)/math.log(rank+2) 
                break 
        cnt += 1
    return round(dcg_sum / cnt if cnt > 0 else 0, 4)

def recall_at_K(data_frame, k=1):
    group_tops = data_frame.groupby('s_id')
    df = data_frame.loc[data_frame['label']==1]
    cnt = 0
    recall = 0.0
    for s_id, group in group_tops:
        hits = 0
        tu = df.loc[df['s_id']==s_id]
        for index, row in group.head(k).iterrows():
            hits += 1 if row['label'] == 1 else 0      
        recall += round(hits / len(tu) if len(tu) > 0 else 0, 4)
        cnt +=1
    return recall/cnt

def precision_at_K(data_frame, k=1):
    group_tops = data_frame.groupby('s_id')
    cnt = 0
    hits = 0
    for s_id, group in group_tops:
        for index, row in group.head(k).iterrows():
            hits += 1 if row['label'] == 1 else 0      
        cnt += k
    return round(hits / cnt if cnt > 0 else 0, 4)
def Hit_at_K(data_frame, k=1):
    group_tops = data_frame.groupby('s_id')
    cnt = 0
    hits = 0
    for s_id, group in group_tops:
        for index, row in group.head(k).iterrows():
            if row['label'] == 1:
                hits += 1 
                break       
        cnt += 1
    return round(hits / cnt if cnt > 0 else 0, 4)

def MRR(data_frame):
    group_tops = data_frame.groupby('s_id')
    mrr_sum = 0
    for s_id, group in group_tops:
        rank = 0
        for i, (index, row) in enumerate(group.iterrows()):
            rank += 1
            if row['label'] == 1:
                mrr_sum += 1.0 / rank
                break
    return mrr_sum / len(group_tops)


def clean_text(text):
    """Replace multiple spaces, tabs, or newlines with a single space and trim."""
    cleaned_text = re.sub(r'\s+', ' ', text)
    return cleaned_text.strip()

def results_to_df_db(res: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(res)
    
    group_sort = df.groupby("s_id", group_keys=False).apply(
        lambda x: x.sort_values("pred", ascending=True)
    ).reset_index(drop=True)
    
    return group_sort

def results_to_df_llm(res: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(res)
    
    group_sort = df.groupby("s_id", group_keys=False).apply(
        lambda x: x.sort_values("rank", ascending=True)
    ).reset_index(drop=True)
    
    return group_sort