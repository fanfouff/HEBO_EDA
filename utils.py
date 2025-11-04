# utils.py：公共工具函数，供 optimization_multi.py 和 HEBO_muti_EDA.py 调用
import multiprocessing
import time
import signal
import pyAether as ae
import multiprocessing
import time
import signal

def monitor_processes(processes, status_queue, timeout=3600):
    """
    修改后的监控函数：
    - 只监控进程是否存活 (is_alive)。
    - 不再从 status_queue 中 .get() 任何数据。
    - 确保在返回前 .join() 所有已完成的进程。
    """
    print(f"Main process started [PID={multiprocessing.current_process().pid}]")
    start_time = time.time()
    
    def handle_signal(signum, frame):
        print("\nTermination signal received, stopping child processes...")
        for p in processes:
            if p.is_alive():
                p.terminate()
        exit(1)
    
    signal.signal(signal.SIGINT, handle_signal)
    
    # --- 修正开始 ---
    # 主监控循环
    while time.time() - start_time < timeout:
        
        # 1. 检查有多少进程仍在运行
        active_count = sum(1 for p in processes if p.is_alive())
        
        # 2. 如果所有进程都结束了
        if active_count == 0:
            print("All child processes completed!")
            
            # 3. (关键) 必须 join() 所有进程，以确保它们完全退出
            #    并已将所有数据刷新到队列中，然后才能返回。
            print("Joining all child processes...")
            for p in processes:
                p.join() # 等待进程完全终止
            
            return True # 成功返回
        
        # 4. 如果还有进程在运行，短暂休眠后继续检查
        time.sleep(1)
    # --- 修正结束 ---
    
    # --- 以下是旧代码中保留的超时逻辑 ---
    print(f"\nTimeout warning: {timeout} seconds reached, terminating remaining processes")
    for p in processes:
        if p.is_alive():
            p.terminate() # 强制终止
            p.join() # 等待终止完成
    return False

def copy_multi_process_libs(args, ae_parallel=4):
    """原 HEBO_muti_EDA.py 中的 copy_multi_process_libs 函数，迁移至此（补充参数默认值）"""
    for i in range(ae_parallel):
        lib_name = args.ae_lib + f"_task{i}"
        ret = ae.aeCopyLib(args.ae_lib, lib_name)
        if ret:
            print(f"==== Copy {args.ae_lib} to {lib_name} success!!!")
        else:
            print(f"==== Copy {args.ae_lib} to {lib_name} failed!!!")
