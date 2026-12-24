import os
import numpy as np
import json
from sklearn.metrics import roc_auc_score
import random
from system.system_client import Eeg_classifier
from eeg_validity import has_eeg
seed = 2021
random.seed(seed)
np.random.seed(seed)

def per_thread(u, u2info, reload, mode):
    if os.path.exists(f'../release/idx2eeg_score/{u}.json') and reload == False:
        return
    idx2eeg_score = {}
    y_true_list = {'land':[], 'serp':[]}
    y_pred_list = {'land':[], 'serp':[]}
    y_true_all = {'land':[], 'serp':[]}
    y_pred_all = {'land':[], 'serp':[], 'land_specific':[], 'land_general':[], 'serp_specific':[], 'serp_general':[]}
    re = {'land_all':[], 'serp':[], 'serp_all':[]}
    raw_q2raw_d2info = u2info[u]['raw_q2raw_d2info']
    classifier = Eeg_classifier(u)
    re['skipped_empty'] = {'serp': 0, 'land': 0}
    with open(f'../release/idx2eeg/{u}.json') as f:
        idx2eeg = json.load(f)
    idx_sets = []
    for raw_q in raw_q2raw_d2info.keys():
        d2score = {}
        for item in raw_q2raw_d2info[raw_q]:
            idx = item['idx']
            if idx not in idx_sets:
                idx_sets.append(idx)
            else:
                continue    
            eeg = idx2eeg.get(str(idx))
            motion = item['motion']
            if not has_eeg(eeg):
                re['skipped_empty'][motion] += 1
                continue
            anno = int(item['score'] > (2 if motion == 'land' else 1))
            prediction = classifier.add_data(raw_q, item['raw_d'], eeg, anno, motion == 'land')
            if prediction is None:
                re['skipped_empty'][motion] += 1
                continue
            if motion == 'serp':
                d2score[item['raw_d']] = item['score']
            y_pred, y_pred_general, y_pred_specific = prediction
            idx2eeg_score[idx] = y_pred
            y_pred_all[f"{item['motion']}_specific"].append(y_pred_specific)
            y_pred_all[f"{item['motion']}_general"].append(y_pred_general)
            y_true_list[item['motion']].append(anno)
            y_pred_list[item['motion']].append(y_pred)
        if d2score:
            classifier.add_label(raw_q, d2score)
        if len(y_true_list['serp']) > 0:
            if np.std(y_true_list['serp']) > 0:
                re['serp'].append(roc_auc_score(y_true_list['serp'], y_pred_list['serp']))
            y_true_all['serp'] += y_true_list['serp']
            y_pred_all['serp'] += y_pred_list['serp']
            y_true_list['serp'] = []
            y_pred_list['serp'] = []
    y_true_all['land'] = y_true_list['land']
    y_pred_all['land'] = y_pred_list['land']
    for motion in ('land', 'serp'):
        labels = y_true_all[motion]
        re[motion + '_all'] = roc_auc_score(labels, y_pred_all[motion]) if len(set(labels)) > 1 else None
    print(u, 'skipped empty EEG:', re['skipped_empty'], 'serp per task:',
          np.mean(re['serp']) if re['serp'] else None, 'serp all:', re['serp_all'],
          'landing page all:', re['land_all'])

    with open(f'../release/idx2eeg_score/{u}.json', 'w') as f:
        json.dump(idx2eeg_score, f)
    re['serp_info'] = [y_true_all['serp'], y_pred_all['serp'], y_pred_all['serp_specific'], y_pred_all['serp_general']]
    re['land_info'] = [y_true_all['land'], y_pred_all['land'], y_pred_all['land_specific'], y_pred_all['land_general']]
    return re

def print_error(e):
    print('e: ', e)

def load_eeg2(u2info, reload= False, mode = ''):
    u_list = list(u2info.keys())
    from multiprocessing.pool import Pool
    pool = Pool(40)
    task_list = []
    all_metric_dic = {}
    for u in u_list:
        task_list.append(pool.apply_async(per_thread, args = (u, u2info, reload, mode), error_callback = print_error))
    pool.close()
    pool.join()
    for i, task in enumerate(task_list):
        result = task.get()
        if result is not None:
            all_metric_dic[u_list[i]] = result
    for key in ['serp', 'serp_all', 'land_all']:
        values = [np.mean(r[key]) for r in all_metric_dic.values()
                  if r[key] is not None and (key != 'serp' or r[key])]
        print(key, np.mean(values) if values else None)
    if len(all_metric_dic) != len(u_list):
        return  # Do not overwrite complete metrics on a partial cache hit.
    json.dump(all_metric_dic, open(f'../results/part0_eeg_prediction_performance.json', 'w'))

if __name__ == '__main__':
    u2info = json.load(open('../release/u2info.json'))
    load_eeg2(u2info, True, )
    










