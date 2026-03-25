#!/usr/bin/env python
import os
import sys
import subprocess
import time
import socket
import logging
import argparse
import psutil
import signal

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def check_port_in_use(port):
    """检查端口是否被占用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('localhost', port)) == 0

def find_process_by_port(port):
    """查找占用指定端口的进程"""
    processes = []
    try:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                for conn in proc.connections(kind='inet'):
                    if conn.laddr.port == port:
                        processes.append(proc)
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                pass
    except Exception as e:
        logger.error(f"查找进程时出错: {e}")
    return processes

def kill_process_by_port(port, force=False):
    """杀死占用指定端口的进程"""
    processes = find_process_by_port(port)
    
    if not processes:
        logger.info(f"未找到占用端口 {port} 的进程")
        return False
    
    logger.info(f"找到 {len(processes)} 个占用端口 {port} 的进程")
    
    for proc in processes:
        try:
            logger.info(f"正在终止进程: PID={proc.pid}, 名称={proc.name()}, 命令行={' '.join(proc.cmdline() if proc.cmdline() else [])}")
            if force:
                proc.kill()  # 强制终止
            else:
                proc.terminate()  # 请求终止
            
            # 等待进程终止
            try:
                proc.wait(timeout=3)
                logger.info(f"进程 {proc.pid} 已终止")
            except psutil.TimeoutExpired:
                logger.warning(f"等待进程 {proc.pid} 终止超时，尝试强制终止")
                proc.kill()
        except Exception as e:
            logger.error(f"终止进程 {proc.pid} 时出错: {e}")
    
    # 验证端口是否已释放
    time.sleep(1)
    if check_port_in_use(port):
        logger.warning(f"端口 {port} 仍被占用")
        return False
    else:
        logger.info(f"端口 {port} 已释放")
        return True

def find_available_port(start_port, max_attempts=10):
    """查找可用端口"""
    port = start_port
    for _ in range(max_attempts):
        if not check_port_in_use(port):
            return port
        port += 1
    return None

def start_api_server(port=8080, host='0.0.0.0', debug=False):
    """启动API服务器"""
    logger.info(f"正在启动API服务器，端口: {port}")
    
    # 构建命令
    cmd = [sys.executable, "src/api_server.py", "--port", str(port), "--host", host]
    if debug:
        cmd.append("--debug")
    
    try:
        # 启动服务器进程
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        
        logger.info(f"API服务器启动成功，PID: {process.pid}")
        
        # 监控输出
        while process.poll() is None:
            # 读取并打印输出
            stdout_line = process.stdout.readline().strip()
            if stdout_line:
                print(f"[服务器] {stdout_line}")
            
            stderr_line = process.stderr.readline().strip()
            if stderr_line:
                print(f"[服务器错误] {stderr_line}")
        
        # 进程已终止
        returncode = process.poll()
        logger.info(f"API服务器进程已终止，返回码: {returncode}")
        
        # 检查是否有错误输出
        stderr_output = process.stderr.read()
        if stderr_output:
            logger.error(f"服务器错误输出: {stderr_output}")
        
        return returncode == 0
    except Exception as e:
        logger.error(f"启动API服务器时出错: {e}")
        return False

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='FabricLens后端服务器管理工具')
    parser.add_argument('--port', type=int, default=8080, help='服务器端口')
    parser.add_argument('--alternative-port', type=int, default=8081, help='备用端口')
    parser.add_argument('--host', default='0.0.0.0', help='服务器主机')
    parser.add_argument('--debug', action='store_true', help='启用调试模式')
    parser.add_argument('--force-kill', action='store_true', help='强制终止占用端口的进程')
    parser.add_argument('--auto-port', action='store_true', help='自动查找可用端口')
    args = parser.parse_args()
    
    port = args.port
    
    # 检查端口是否被占用
    if check_port_in_use(port):
        logger.warning(f"端口 {port} 已被占用")
        
        # 显示占用进程信息
        processes = find_process_by_port(port)
        for proc in processes:
            logger.info(f"占用进程: PID={proc.pid}, 名称={proc.name()}, 命令行={' '.join(proc.cmdline() if proc.cmdline() else [])}")
        
        # 尝试终止占用进程
        if args.force_kill:
            logger.info(f"尝试终止占用端口 {port} 的进程")
            if kill_process_by_port(port, force=True):
                logger.info(f"成功释放端口 {port}")
            else:
                logger.error(f"无法释放端口 {port}")
                
                if args.auto_port:
                    # 尝试使用备用端口
                    available_port = find_available_port(args.alternative_port)
                    if available_port:
                        logger.info(f"使用备用端口 {available_port}")
                        port = available_port
                    else:
                        logger.error(f"无法找到可用端口，退出")
                        return 1
                else:
                    logger.info(f"尝试使用备用端口 {args.alternative_port}")
                    if check_port_in_use(args.alternative_port):
                        logger.error(f"备用端口 {args.alternative_port} 也被占用，退出")
                        return 1
                    port = args.alternative_port
        else:
            if args.auto_port:
                # 查找可用端口
                available_port = find_available_port(args.alternative_port)
                if available_port:
                    logger.info(f"使用自动找到的端口 {available_port}")
                    port = available_port
                else:
                    logger.error(f"无法找到可用端口，退出")
                    return 1
            else:
                # 使用备用端口
                logger.info(f"尝试使用备用端口 {args.alternative_port}")
                if check_port_in_use(args.alternative_port):
                    logger.error(f"备用端口 {args.alternative_port} 也被占用，退出")
                    return 1
                port = args.alternative_port
    
    # 启动API服务器
    success = start_api_server(port=port, host=args.host, debug=args.debug)
    
    if not success:
        logger.error("启动API服务器失败")
        return 1
    
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        logger.info("收到中断信号，正在退出...")
        sys.exit(0) 