from numba.core.ir import Global

import utils,os
from utility import ensure_folder_exists
from dataclasses import dataclass
import numpy as np
import os
from collections import defaultdict
from scipy.sparse import save_npz


multi_group_datasets = ['books', 'slashdot']
global multi_group_dataset



# ----------------- Results Container -----------------
@dataclass
class BaselineResults:
    lfu_losses: np.ndarray
    lfpru_diffs: np.ndarray
    lfn_losses: np.ndarray
    lfprn_diffs: np.ndarray
    fw_losses: np.ndarray
    fw_wdiffs: np.ndarray
    cw_losses: np.ndarray
    cw_wdiffs: np.ndarray
    group_adapted_loss_fw: np.ndarray
    group_adapted_loss_cw: np.ndarray
    group_adapted_loss_lfu: np.ndarray
    group_adapted_loss_lfn: np.ndarray


# ----------------- Baseline Loader -----------------
def load_baseline(G, args) -> BaselineResults:
    """
    Load or compute the baseline loss and transition matrix weight change.
    If the dataset has more than two groups, the lfpru and lfprn loss/weight changes are None.
    """
    ensure_folder_exists(args.revised_res_folder)
    save_path = f"result/{args.dataset_name}/baseline.npy"

    if (not args.loadB) or (not os.path.isfile(save_path)):
        results = run_baselines(G, args)
        ensure_folder_exists(os.path.dirname(save_path))
        np.save(save_path, results, allow_pickle=True)
    else:
        print("loading baseline results")
        results = np.load(save_path, allow_pickle=True).item()

    return results


# ----------------- Baseline Runner -----------------
def run_baselines(G, args) -> BaselineResults:
    print(f'running baselines for {args.dataset_name}')
    labels = np.array([G.nodes[n]['label'] for n in G.nodes])
    labels_cnt = defaultdict(int)
    for label in labels:
        labels_cnt[label] += 1

    n_losses = len(labels_cnt)  # number of groups

    # initialize 12 result arrays
    arrays = [np.zeros(len(args.phi_list)) for _ in range(12)]
    (lfpru_diffs, lfprn_diffs,
     fw_losses, fw_wdiffs,
     cw_losses, cw_wdiffs,
     lfu_losses, lfn_losses,
     group_adapted_loss_fw, group_adapted_loss_cw,
     group_adapted_loss_lfu, group_adapted_loss_lfn) = arrays

    np.random.seed(42)

    for i, phi in enumerate(args.phi_list):
        target_fairness = {j: phi if j == 0 else (1 - phi) / (len(labels_cnt) - 1)
                           for j in range(len(labels_cnt))}
        target_vec = np.array([target_fairness[g] for g in range(n_losses)])

        # --- fairwalk & crosswalk for all baselines---
        wd_fw, P_fw = utils.w_diff_fairwalk(G, phi=target_fairness)
        wd_cw, P_cw = utils.w_diff_crosswalk(G, phi=target_fairness, alpha=0.5, p=2, vanilla=False)
        pr_vec_fw, pr_vec_cw = utils.get_pagerank(G, P_fw)[0], utils.get_pagerank(G, P_cw)[0]
        np.save(f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newPrVec_fw.npy",
                pr_vec_fw)
        np.save(f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newPrVec_cw.npy",
                pr_vec_cw)
        save_npz(f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newP_fw.npz", P_fw)
        save_npz(f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newP_cw.npz", P_cw)


        if args.dataset_name not in multi_group_datasets:
            lfpru_diffs[i], new_P_lfu = utils.w_diff_LFPRU_newP_optimized(G, target_fairness)
            lfprn_diffs[i], new_P_lfn = utils.w_diff_LFPRN_newP_optimized(G, target_fairness)

            save_npz(f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newP_lfu.npz", new_P_lfu)
            save_npz(f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newP_lfn.npz", new_P_lfn)

            if args.dataset_name != "soc-political-retweet":
                pr_vec_lfu, _ = utils.get_pagerank(G, new_P_lfu)
                pr_vec_lfn, _ = utils.get_pagerank(G, new_P_lfn)
                lfu_losses[i] = ((pr_vec_lfu[0] - phi) ** 2 + (pr_vec_lfu[1] - (1 - phi)) ** 2) / 2
                lfn_losses[i] = ((pr_vec_lfn[0] - phi) ** 2 + (pr_vec_lfn[1] - (1 - phi)) ** 2) / 2
                group_adapted_loss_lfu[i] = utils.cross_loss(G, new_P_lfu, target_fairness)
                group_adapted_loss_lfn[i] = utils.cross_loss(G, new_P_lfn, target_fairness)

            else:
                pr_vec_lfu, pr_vec_lfn = utils.pagerank_numpy(new_P_lfu.toarray()), utils.pagerank_numpy(
                    new_P_lfn.toarray())
                grouppr_lfu, grouppr_lfn = utils.twitter_group_pagerank(G,pr_vec_lfu), utils.twitter_group_pagerank(G,pr_vec_lfn)

                lfu_losses[i] = ((grouppr_lfu[0] - phi) ** 2 + (grouppr_lfu[1] - (1 - phi)) ** 2) / 2
                lfn_losses[i] = ((grouppr_lfn[0] - phi) ** 2 + (grouppr_lfn[1] - (1 - phi)) ** 2) / 2
                group_adapted_loss_lfu[i] = utils.cross_loss_twitter(G, new_P_lfu.toarray(), target_fairness)
                group_adapted_loss_lfn[i] = utils.cross_loss_twitter(G, new_P_lfn.toarray(), target_fairness)
                group_adapted_loss_fw[i] = utils.cross_loss_twitter(G, P_fw.toarray(), target_fairness)
                group_adapted_loss_cw[i] = utils.cross_loss_twitter(G, P_cw.toarray(), target_fairness)

            np.save(f'{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newPrVec_lfu.npy',
                    pr_vec_lfu)
            np.save(f'{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_newPrVec_lfn.npy',
                    pr_vec_lfn)


    return BaselineResults(
        lfu_losses, lfpru_diffs, lfn_losses, lfprn_diffs,
        fw_losses, fw_wdiffs, cw_losses, cw_wdiffs,
        group_adapted_loss_fw, group_adapted_loss_cw,
        group_adapted_loss_lfu, group_adapted_loss_lfn
    )




