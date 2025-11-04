# utils.py：公共工具函数，供 optimization_multi.py 和 HEBO_muti_EDA.py 调用
import multiprocessing
import time
import signal
import pyAether as ae

def monitor_processes(processes, status_queue, timeout=3600):
    """原 optimization_multi.py 中的 monitor_processes 函数，迁移至此"""
    print(f"Main process started [PID={multiprocessing.current_process().pid}]")
    start_time = time.time()
    
    def handle_signal(signum, frame):
        print("\nTermination signal received, stopping child processes...")
        for p in processes:
            if p.is_alive():
                p.terminate()
        exit(1)
    
    signal.signal(signal.SIGINT, handle_signal)
    
    while time.time() - start_time < timeout:
        while not status_queue.empty():
            task_id, status, message = status_queue.get()
            print(f"[Monitor] Task {task_id}: {status} -> {message}")
            
            if status in ["COMPLETED", "ERROR"]:
                for p in processes[:]:
                    if p.name == f"Worker-{task_id}":
                        p.join()
                        processes.remove(p)
                        print(f"Task {task_id} removed from monitoring")
        
        active_count = sum(1 for p in processes if p.is_alive())
        if active_count == 0:
            print("All child processes completed!")
            return True
        
        time.sleep(1)
    
    print(f"\nTimeout warning: {timeout} seconds reached, terminating remaining processes")
    for p in processes:
        if p.is_alive():
            p.terminate()
            p.join()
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
