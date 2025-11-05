def main():
    """主优化流程"""
    # === 1. 初始化配置 ===
    # 加载初始参数和设计空间
    initial_params = load_initial_params()  
    design_space = build_design_space(initial_params)
    
    # === 2. 核心优化配置 ===
    opt_config = {
        # 模型配置: 基于高斯过程的贝叶斯优化
        'model_name': 'gpy',                      # 使用GP模型作为代理模型
        'model_config': {
            'num_epochs': 120,                    # 增加训练轮数提高模型精度
            'noise_lb': 1e-4,                     # 设置噪声下界防止过拟合
            'pred_likeli': True,                  # 启用预测似然增强鲁棒性
            'kernel': {
                'name': 'rbf',                    # 径向基函数核
                'lengthscale': 0.15,              # 减小长度尺度防止过拟合
                'variance': 0.4                   # 降低核方差控制模型复杂度
            }
        },
        
        # 采集函数配置: 平衡探索与开发
        'acq_config': {
            'acq_name': 'GeneralAcq',             # 通用采集函数
            'kappa': 0.3,                         # 降低探索强度 (0.1-0.3)
            'c_kappa': 0.05,                      # 约束项保守系数 (0.05-0.1)
            'use_noise': False                    # 禁用随机噪声保持稳定性
        },
        
        # 信任域配置: 动态参数控制
        'trust_region': {
            'initial_scale': 0.15,                # 初始范围±15%
            'min_scale': 0.05,                    # 最小范围±5%
            'decay_rate': 0.95                    # 每轮收缩5%
        },
        
        # 进化算法配置: 优化采集函数
        'evo_pop': 15,                            # 进化算法种群大小
        'evo_iters': 40                           # 进化算法迭代次数
    }
    
    # === 3. 参数安全边界初始化 ===
    # 为每个参数设置初始值±15%的安全范围
    for param_name in design_space.para_names:
        param = design_space.paras[param_name]
        if param.is_numeric:  # 仅数值型参数需要边界约束
            # 提取参数分组和名称 (格式: group_param)
            group, name = param_name.split('_')  
            init_val = initial_params[group][name]
            
            # 计算安全范围 (确保最小变化量0.05)
            safe_range = max(0.05, abs(init_val * 0.15))
            
            # 更新参数边界 (同时考虑参数原始边界)
            param.lb = max(param.lb, init_val - safe_range)
            param.ub = min(param.ub, init_val + safe_range)
    
    # === 4. 创建优化器 ===
    from hebo.optimizers import GeneralBO
    opt = GeneralBO(
        space=design_space,
        num_obj=1,                   # 单目标优化
        num_constr=0,                 # 无约束
        **opt_config                  # 应用配置
    )
    
    # === 5. 信任域动态控制 ===
    current_best = None               # 当前最优参数
    best_performance = float('inf')   # 最佳性能值
    trust_scale = opt_config['trust_region']['initial_scale']
    
    def apply_trust_region(suggestion):
        """应用信任域修复参数"""
        nonlocal trust_scale
        
        # 初始阶段使用固定边界
        if current_best is None:
            return suggestion
        
        repaired = suggestion.copy()
        
        for param_name in design_space.para_names:
            param = design_space.paras[param_name]
            if param.is_numeric:
                # 获取当前最优值
                best_val = current_best[param_name]
                
                # 计算动态信任域边界
                current_lb = max(param.lb, best_val * (1 - trust_scale))
                current_ub = min(param.ub, best_val * (1 + trust_scale))
                
                # 修复越界参数
                if repaired[param_name] < current_lb:
                    repaired[param_name] = current_lb
                elif repaired[param_name] > current_ub:
                    repaired[param_name] = current_ub
                
                # 特殊处理: 整数参数四舍五入
                if param.is_discrete:
                    repaired[param_name] = round(repaired[param_name])
        
        # 收缩信任域 (但保持最小值)
        trust_scale = max(
            opt_config['trust_region']['min_scale'],
            trust_scale * opt_config['trust_region']['decay_rate']
        )
        return repaired

    # === 6. 优化主循环 ===
    n_iter = 60  # 总迭代次数
    
    for i in range(n_iter):
        # 6.1 获取新建议点
        new_suggestions = opt.suggest(n_suggestions=1)  # 单点建议
        
        # 6.2 应用信任域修复
        raw_suggestion = new_suggestions.iloc[0].to_dict()
        repaired_suggestion = apply_trust_region(raw_suggestion)
        repaired_df = pd.DataFrame([repaired_suggestion])
        
        # 6.3 评估新参数配置
        performance = evaluate_model(repaired_df)
        
        # 6.4 更新当前最优解
        if current_best is None or performance < best_performance:
            current_best = repaired_suggestion
            best_performance = performance
        
        # 6.5 记录参数变化
        log_parameter_changes(i, raw_suggestion, repaired_suggestion, trust_scale)
        
        # 6.6 反馈观测数据
        opt.observe_new_data(repaired_df, np.array([[performance]]))
    
    # === 7. 返回优化结果 ===
    return opt.best_x

def log_parameter_changes(iter, raw, repaired, trust_scale):
    """记录参数变化日志"""
    log_msg = f"Iteration {iter}: Trust Region={trust_scale*100:.1f}%\n"
    
    for param_name in design_space.para_names:
        param = design_space.paras[param_name]
        if param.is_numeric:
            # 原始建议值
            raw_val = raw.get(param_name, "N/A")
            
            # 修复后值
            rep_val = repaired.get(param_name, "N/A")
            
            # 计算相对变化
            if isinstance(rep_val, (int, float)) and isinstance(raw_val, (int, float)):
                delta = (rep_val - raw_val) / max(1e-9, abs(raw_val))
                change_indicator = f"Δ{delta*100:+.1f}%"
            else:
                change_indicator = ""
            
            # 记录信息
            param_type = type(param).__name__
            safe_range = f"[{param.lb:.4f}, {param.ub:.4f}]"
            log_msg += (
                f"  - {param_name}({param_type}): "
                f"Raw={raw_val:.4f} → Final={rep_val:.4f} "
                f"{change_indicator} | SafeRange={safe_range}\n"
            )
    
    logging.info(log_msg)

def evaluate_model(params):
    """评估参数性能 (用户自定义实现)"""
    # 这里应替换为实际模型评估逻辑
    # 示例: 返回模拟性能指标
    return np.random.rand()

