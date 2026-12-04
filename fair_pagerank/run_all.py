# move functions in main.py here such that main can be run in command line, easy to change.

# two group, basic constraint, fairgd and crossgd included.
import sys, copy
print(sys.executable)
from utility import dataloader, ensure_folder_exists, visualize_loss_n_wdiff, visualize_loss_n_wdiff_only_legend
from tqdm import tqdm
from  LoadBaseline import load_baseline
from fairGD import FairGD
import os
import numpy as np
from scipy.sparse import save_npz
from LoadBaseline import BaselineResults

def run_fgd(G, args, save_best_P = False):

    if args.adapt:
        print(f'Running GroupAdat algorithm with constraint = {args.delta}')
    else:
        print(f'Running FairGD algorithm with constraint = {args.delta}')

    for i in tqdm(range(len(args.phi_list))): # i, phi in enumerate phi_list
        phi = args.phi_list[i]
        print(f'running phi = {phi}')
        folder = f'result/debug_{args.debug}/Adapted_{args.adapt}/Constrainted_{args.delta}/{args.dataset_name}/phi_{phi:.1g}'
        ensure_folder_exists(folder)
        filename = f'{folder}/loss_change_list.txt'

        for lridx, lr in enumerate( args.lr_list):

            print(f'running {lridx+1} out of  {len(args.lr_list)} learning rates')

            fgd = FairGD(G)

            # important: save original P as sparse array, save prvector as np array
            if not os.path.isfile(f'{args.revised_res_folder}/{args.dataset_name}_oriP.npz'):
                save_npz(f'{args.revised_res_folder}/{args.dataset_name}_oriP.npz', fgd.P)
                ori_pr = fgd.pagerank()
                np.save(f'{args.revised_res_folder}/{args.dataset_name}_oriPrVec.npy', ori_pr)

            target_fairness = {i: phi if i == 0 else (1 - phi) / (fgd.n_labels - 1) for i in range(fgd.n_labels)}

            if args.adapt:
                x, loss, w_diff = fgd.run_cfpr(targets=target_fairness, lr=lr, max_change=1e3, max_iter=args.max_iter,  delta = args.delta, epsilon=args.epsilon)
            else:
                x, loss, w_diff = fgd.run_fpr(targets=target_fairness, lr=lr, max_change=1e3,  max_iter=args.max_iter,  delta = args.delta, epsilon=args.epsilon)


            with open(filename, 'a+') as f:
                for iter_idx, (a, b) in enumerate(zip(loss, w_diff), start=0):
                    f.write(f"{a} {b} {iter_idx} {lr}\n")

        if save_best_P:  # run only for one (lr, maxiter)
            prefix = f"{args.revised_res_folder}/{args.dataset_name}_{phi:.1f}_"
            method = "adaptfgd" if args.adapt else "fgd"
            suffix = "" if args.delta is False else f"({args.delta:.1f},{args.epsilon:.1f})"
            fp_P = f"{prefix}{method}{suffix}_newP.npz"
            fp_Pr = f"{prefix}{method}{suffix}_newPrVec.npy"

            newP = fgd.P
            save_npz(fp_P, newP)
            print(f'save {args.dataset_name} new P with delta = {args.delta} and epsilon = {args.epsilon}')

            new_pr = fgd.pagerank()
            np.save(fp_Pr, new_pr)
            print(f'saved type {type(new_pr)} to file {fp_Pr}')


def search_best_result(args, baseline_losses,baseline_widffs, G):

    min_loss_list = []
    best_trade_list = []

    folder_fp  = f'result/debug_{args.debug}/Adapted_{args.adapt}/Constrainted_{args.delta}/{args.dataset_name}'
    for phi_index, phi in enumerate(args.phi_list):

        folder = f'{folder_fp}/phi_{phi:.1g}'
        filename = f'{folder}/loss_change_list.txt'

        result_matrix = np.loadtxt(filename)

        result_matrix = result_matrix[result_matrix[:, 1] > 0] # loss
        result_matrix = result_matrix[result_matrix[:, 0] > 0]  # change

        best_base_loss = np.min(baseline_losses[:, phi_index])
        best_base_wdif = np.min(baseline_widffs[:, phi_index])

        tradeoff_arr  =  (result_matrix[:,0]/best_base_loss) ** args.alpha[phi_index] * (result_matrix[:,1]/best_base_wdif) ** args.eta[phi_index]
        best_trade_idx = np.argmin(tradeoff_arr)
        bestTradeOff_sol = result_matrix[best_trade_idx]

        min_loss_idx = np.argmin(result_matrix[:, 0])
        minLoss_sol = result_matrix[min_loss_idx]

        # obtain best learning rate and iteration that leads to the best solution, run fpr/cfpr again, and save correponding results
        best_lr = minLoss_sol[3]
        best_iter = minLoss_sol[2]
        args_copy = copy.deepcopy(args)
        args_copy.lr_list = [best_lr]
        args_copy.max_iter = int(best_iter)
        args_copy.phi_list = [phi]

        if args.saveP:
            run_fgd(G, args_copy,save_best_P=True)


        min_loss_list.append(minLoss_sol)
        best_trade_list.append(bestTradeOff_sol)


    min_loss_list = np.array(min_loss_list)
    best_trade_list = np.array(best_trade_list)

    np.savetxt(f'{folder_fp}/minimum_loss_solution.txt', min_loss_list)
    np.savetxt(f'{folder_fp}/best_tradeoff_solution.txt', best_trade_list)


    return  min_loss_list[:,0], min_loss_list[:,1], best_trade_list[:,0], best_trade_list[:,1]


def main(args):

    full_philist = 0.1 * (np.arange(9) + 1)
    selected_phi_indices = [
        np.where(np.isclose(full_philist, val))[0][0]
        for val in args.phi_list
        if np.any(np.isclose(full_philist, val))
    ]

    for dataset_name in args.dataset_list:
        args.dataset_name = dataset_name
        args.lr_list = args.lr_list_dict[dataset_name]

        print(dataset_name)
        G = dataloader(dataset_name)

        # Load all baselines (returns BaselineResults dataclass)
        baseline = load_baseline(G, args)

        # Slice fields by selected phi indices
        def sel(arr):
            return arr[selected_phi_indices]

        baseline = BaselineResults(
            lfu_losses=sel(baseline.lfu_losses),
            lfpru_diffs=sel(baseline.lfpru_diffs),
            lfn_losses=sel(baseline.lfn_losses),
            lfprn_diffs=sel(baseline.lfprn_diffs),
            fw_losses=sel(baseline.fw_losses),
            fw_wdiffs=sel(baseline.fw_wdiffs),
            cw_losses=sel(baseline.cw_losses),
            cw_wdiffs=sel(baseline.cw_wdiffs),
            group_adapted_loss_fw=sel(baseline.group_adapted_loss_fw),
            group_adapted_loss_cw=sel(baseline.group_adapted_loss_cw),
            group_adapted_loss_lfu=sel(baseline.group_adapted_loss_lfu),
            group_adapted_loss_lfn=sel(baseline.group_adapted_loss_lfn),
        )

        loss_list, wdiff_list, trade_loss_list, trade_wdif_list, method_names = [], [], [], [], []

        ##################### run the FairGD algorithm #####################
        args.delta, args.epsilon = False, False
        if args.run:
            run_fgd(G, args)

        if args.adapt:
            baseline_losses = np.array([baseline.group_adapted_loss_fw,
                                        baseline.group_adapted_loss_cw])
            baseline_widffs = np.array([baseline.fw_wdiffs,
                                        baseline.cw_wdiffs])
            loss_label = '$L_g(\hat{P},\\gamma, v)$'

            baseline_methods = {
                "LFPR_U": (baseline.group_adapted_loss_lfu, baseline.lfpru_diffs),
                "LFPR_N": (baseline.group_adapted_loss_lfn, baseline.lfprn_diffs),
                "FairWalk": (baseline.group_adapted_loss_fw, baseline.fw_wdiffs),
                "CrossWalk": (baseline.group_adapted_loss_cw, baseline.cw_wdiffs),
            }
        else:
            baseline_losses = np.array([baseline.lfu_losses,
                                        baseline.lfn_losses,
                                        baseline.fw_losses,
                                        baseline.cw_losses])
            baseline_widffs = np.array([baseline.lfpru_diffs,
                                        baseline.lfprn_diffs,
                                        baseline.fw_wdiffs,
                                        baseline.cw_wdiffs])
            loss_label = '$L(\hat{P},\\gamma, v)$'

            baseline_methods = {
                "LFPR_U": (baseline.lfu_losses, baseline.lfpru_diffs),
                "LFPR_N": (baseline.lfn_losses, baseline.lfprn_diffs),
                "FairWalk": (baseline.fw_losses, baseline.fw_wdiffs),
                "CrossWalk": (baseline.cw_losses, baseline.cw_wdiffs),
            }

        fdg_loss, fgd_wdiff, loss_trade, wdif_trade = search_best_result(args, baseline_losses, baseline_widffs, G)
        loss_list.append(fdg_loss)
        wdiff_list.append(fgd_wdiff)
        trade_loss_list.append(loss_trade)
        trade_wdif_list.append(wdif_trade)
        method_names.append(f'$FairGD$')

        ##################### run FairGD with delta and epsilon #####################
        for delta in [0.1, 0.5]:
            for epsilon in [0.1]:
                args.delta, args.epsilon = delta, epsilon
                if args.run:
                    run_fgd(G, args)
                fdg_loss, fgd_wdiff, loss_trade, wdif_trade = search_best_result(args, baseline_losses, baseline_widffs, G)
                loss_list.append(fdg_loss)
                wdiff_list.append(fgd_wdiff)
                trade_loss_list.append(loss_trade)
                trade_wdif_list.append(wdif_trade)
                method_names.append(f'$FairGD({delta},{epsilon})$')

        ################# append baselines dynamically ###############
        fig_folder = f'fig/debug_{args.debug}/Adapt_{args.adapt}'
        ensure_folder_exists(fig_folder)

        if dataset_name not in ["books", "slashdot"]:
            for name, (loss, wdiff) in baseline_methods.items():
                loss_list.append(loss)
                trade_loss_list.append(loss)
                wdiff_list.append(wdiff)
                trade_wdif_list.append(wdiff)
                method_names.append(f"${name}$")
        else:
            for name in ["FairWalk", "CrossWalk"]:
                loss, wdiff = baseline_methods[name]
                loss_list.append(loss)
                trade_loss_list.append(loss)
                wdiff_list.append(wdiff)
                trade_wdif_list.append(wdiff)
                method_names.append(f"${name}$")

        ################# prepare matrices ###################
        loss_matrix = np.array(loss_list).T
        trade_loss_matrix = np.array(trade_loss_list).T
        wdif_matrix = np.array(wdiff_list).T
        trade_wdif_matrix = np.array(trade_wdif_list).T

        ################# visualization ######################
        if args.plot:
            visualize_loss_n_wdiff(args.dataset_name, loss_matrix,
                                   f"{dataset_name}_Loss.pdf", None,
                                   loss_label, args.phi_list, method_names, fig_folder)
            visualize_loss_n_wdiff(args.dataset_name, wdif_matrix,
                                   f"{dataset_name}_change.pdf", None,
                                   '$\\Delta_P$', args.phi_list, method_names, fig_folder)
            visualize_loss_n_wdiff(args.dataset_name, trade_loss_matrix,
                                   f"{dataset_name}_Loss_trade.pdf", None,
                                   loss_label, args.phi_list, method_names, fig_folder)
            visualize_loss_n_wdiff(args.dataset_name, trade_wdif_matrix,
                                   f"{dataset_name}_change_trade.pdf", None,
                                   '$\\Delta_P$', args.phi_list, method_names, fig_folder)

        print(loss_matrix)
        print(wdif_matrix)
        print(trade_loss_matrix)
        print(trade_wdif_matrix)

        if dataset_name == 'blogs':
            visualize_loss_n_wdiff_only_legend(
                np.zeros((wdif_matrix.shape[0], wdif_matrix.shape[1])),
                'only_legend.pdf',
                None,
                'Relative Change on Transition Matrix',
                args.phi_list,
                method_names,
                fig_folder,
                Adapt=args.adapt
            )



def main_baseline(args):  # call this to make sure all changes are loaded properly
    for dataset_name in args.dataset_list:
        args.dataset_name = dataset_name
        G = dataloader(dataset_name)
        baseline = load_baseline(G, args)
