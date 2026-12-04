from run_all import *
import argparse
from OtherExps import *

if __name__ == '__main__':


    parser = argparse.ArgumentParser(description="Process some parameters.")

    parser.add_argument('-debug', type=lambda x: bool(int(x)), required=False, default=False,
                        help="Enable debug version (1 for True, 0 for False)")
    parser.add_argument('-loadB', type=int, required=False, default=True, help="Load baseline result")
    parser.add_argument('-txt', type=lambda x: bool(int(x)), required=False, default=False,
                        help="Enable text mode (1 for True, 0 for False)")
    parser.add_argument('-adapt', type=lambda x: bool(int(x)), required=False, default=True,
                        help="group adapted mode (1 for True, 0 for False)")  # set this to True to run the group adapted version
    parser.add_argument('-max_iter', type=int, required=False, default=50, help="Maximum iterations")
    parser.add_argument('-run', type=lambda x: bool(int(x)), required=False, default=True, help="train FairGD, or load saved txt?")
    parser.add_argument('-plot', type=lambda x: bool(int(x)), required=False, default=1, help="whether plot loss and weight change fig")

    # Parse arguments
    args = parser.parse_args()
    args.phi_list = 0.1 * (np.arange(9) + 1)  # phi is the target fairness score for group 1.
    args.dataset_list = [ 'books', 'blogs','mind','soc-political-retweet', 'slashdot']
    args.dataset_list = ['blogs']
    args.lr_list_dict = {name: [0.001,0.01,0.1,1,10,100,1000] for name in args.dataset_list}
    args.lr_list_dict = {name: [1] for name in args.dataset_list}
    args.revised_res_folder = 'result/revised'

    args.saveP = True  # set this to true if you want to get spearman ranking results
    # fairGD can trade loss for smaller weight change and vise versa. set eta and alpha values to find the best trade off.
    args.eta = np.array([1,1,1,1,5,5,5,5,5])  # this is for punishing loss
    args.alpha = np.array([1,1,1,1,1,1,1,1,1])  # this is for punishing weight

    # set args.loadB to False if this is the first time you run the code.
    # once you have saved the baseline results, you can set args.loadB = True.

    args.loadB = False
    if not args.loadB:
        main_baseline(args)

    args.adapt = False # adapt=false indicate this is phi-pagerank problem
    args.run = True # set this to be false, if you do not need to run gradient descent, but only need to print results/plot figures.
    main(args)


    args.adapt = True  # adapt = True indicate this is group-adapted-phi-pagerank problame
    args.run = True
    main(args)


    if args.saveP:
        for dataset_name in args.dataset_list:
            if dataset_name not in ['slashdot','books']:
                method_names = ['fw', 'cw', 'lfu', 'lfn', 'fgd', 'fgd(0.1,0.1)', 'fgd(0.5,0.1)', 'adaptfgd', 'adaptfgd(0.1,0.1)',
                 'adaptfgd(0.5,0.1)']
            else:
                method_names = ['fw', 'cw', 'fgd', 'fgd(0.1,0.1)', 'fgd(0.5,0.1)', 'adaptfgd', 'adaptfgd(0.1,0.1)',
                 'adaptfgd(0.5,0.1)']

            print('Dataset:', dataset_name)
            args.dataset_name = dataset_name
            produce_spearman_coefficient_4_pagerank(args,method_names)
            # visualization_karate_graph(args)  # this is the case study
            produce_spearman_coefficient_4_edge_weights(args,method_names)


