import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from pymoo.problems import get_problem
from pymoo.util.plotting import plot
from pymoo.util.dominator import Dominator


problem = get_problem("zdt1", n_var = 5)
plot(problem.pareto_front())

dim = problem.n_var
num_obj = problem.n_obj
num_constr = problem.n_constr
def obj(param : pd.DataFrame) -> np.ndarray:
    names = ['x' + str(i) for i in range(problem.n_var)]
    print('names:', names,flush=True)
    x   = param[names].values
    print('x:', x,flush=True)
    out = {}
    problem._evaluate(x,out)
    o = out['F'].reshape(x.shape[0], num_obj)
    print('o:', o,flush=True)
    if num_constr > 0:
        c = out['G'].reshape(x.shape[0], num_constr)
        print('o,c:', np.hstack([o,c]),flush=True)
    else:
        c = np.zeros((x.shape[0],0))
    return np.hstack([o,c])

def extract_pf(points : np.ndarray) -> np.ndarray:
    dom_matrix = Dominator().calc_domination_matrix(points,None)
    is_optimal = (dom_matrix >= 0).all(axis = 1)
    return points[is_optimal]
from hebo.design_space.design_space import DesignSpace

lb,ub  = problem.bounds()
params = [{'name' : 'x' + str(i), 'type' : 'num', 'lb' : lb[i], 'ub' : ub[i]} for i in range(dim)]
space  = DesignSpace().parse(params)
samp = space.sample(5)
print('Sampled Data_size:')
x,xe = space.transform(samp)
print(f'param x:{x.shape}, xe:{xe.shape}')
from hebo.optimizers.general import GeneralBO
conf = {}
conf['num_epochs'] = 100
opt = GeneralBO(space, num_obj, num_constr, model_config = conf)
import time
start_time = time.time()
for i in range(100):
    rec = opt.suggest(n_suggestions=4)
    opt.observe(rec, obj(rec))
end_time = time.time()
print('Total optimization time for 10 iterations: %.2f seconds' % (end_time-start_time))
feasible_y = extract_pf(opt.y)
rand_y     = extract_pf(obj(space.sample(opt.y.shape[0])))
plt.plot(feasible_y[:,0], feasible_y[:,1], 'x', color = 'r', label = 'BO')
plt.savefig("BO.png", dpi=300, bbox_inches='tight')
plt.plot(rand_y[:,0], rand_y[:,1], 'x', color = 'b', label = 'Rand')
plt.savefig("Rand.png", dpi=300, bbox_inches='tight')
plt.title('Number of Pareto optimal points from BO: %d' % feasible_y.shape[0])
plt.legend()