# Fair-Pagerank-via-Edge-Rewighting
This is the python code for The WSDM submission Fair pagerank via edge rewighting

# How to use the code
## Install requirements in requirement.txt. 
There are special package dependencies among networkx, scipy, skit-learn and numpy that needs to be satisfied.
The authors works with python 3.9.

## Parameter setting
Simply run `main.py`.

Setting `Adapt = False` corresponds to the phi-fair pagerank problem, setting `Adapt = True` correponds to the group-adapted fair pagerank problem.

Setting `delta = False` corresponds to constraint $C(P)$, i.e., if $P[i,j] = 0$ then $\hat{P}[i,j]=0$, setting `delta = True` corresponds to constraint $C'(P)$, i.e.,  $  \delta P[i,j] -\epsilon <= \hat{P}[i,j] <= \delta P[i,j] + \epsilon$.

Set `run = True` to train the FairGD and GoupAdaptGD algorithm. The result from grid search will be saved in txt files under `result` folder. Set `run = False` to read the saved results, and you can find the best loss-change trade off by tuning args.alpha and args.eta.

Set `plot = True` to generate plots.




