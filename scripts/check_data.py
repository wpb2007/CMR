import time

def load_txt(p):
    lines = []
    with open(p, encoding='utf-8') as f:
        for l in f:
            parts = l.split()
            if len(parts) >= 2:
                lines.append((parts[0], parts[1:]))
    return lines

for dom in ['amazon_books', 'yelp18']:
    t0 = time.time()
    tr = load_txt(f'data/{dom}/train.txt')
    te = load_txt(f'data/{dom}/test.txt')
    ul = load_txt(f'data/{dom}/user_list.txt')
    print(f"{dom}: train={len(tr)}, test={len(te)}, user_list={len(ul)} "
          f"(load {time.time()-t0:.1f}s)")
    tr_ids = set(x[0] for x in tr)
    te_ids = [x[0] for x in te]
    ul_remap = {}
    for org, rem in ul:
        ul_remap[rem] = org
    missing_in_test = [i for i in te_ids if i not in tr_ids]
    print(f"  test users missing from train: {len(missing_in_test)} "
          f"{missing_in_test[:10]}")
    # check duplicates
    dup = len(te_ids) - len(set(te_ids))
    print(f"  dup test user ids: {dup}")
