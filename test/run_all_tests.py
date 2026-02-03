"""
运行所有测试脚本

用于批量运行RAG工具的所有测试。
"""

import os
import sys
import subprocess
from pathlib import Path


def run_test(test_file: str) -> tuple:
    """
    运行单个测试文件
    
    Args:
        test_file: 测试文件路径
        
    Returns:
        (文件名, 是否成功, 输出)
    """
    print(f"\n{'=' * 60}")
    print(f"运行测试: {test_file}")
    print('=' * 60)
    
    try:
        # 设置环境变量，确保测试脚本能够导入项目模块
        env = os.environ.copy()
        project_root = str(Path(__file__).parent.parent)
        if 'PYTHONPATH' in env:
            env['PYTHONPATH'] = project_root + os.pathsep + env['PYTHONPATH']
        else:
            env['PYTHONPATH'] = project_root
        
        result = subprocess.run(
            [sys.executable, test_file],
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
            cwd=project_root
        )
        
        success = result.returncode == 0
        output = result.stdout + result.stderr
        
        return (test_file, success, output)
    except subprocess.TimeoutExpired:
        return (test_file, False, "测试超时")
    except Exception as e:
        return (test_file, False, str(e))


def main():
    """
    主函数：运行所有测试
    """
    test_dir = Path(__file__).parent
    test_files = sorted([
        f for f in test_dir.glob("test_*.py")
        if f.name != "run_all_tests.py"
    ])
    
    if not test_files:
        print("没有找到测试文件")
        return
    
    print(f"找到 {len(test_files)} 个测试文件")
    print("开始运行所有测试...\n")
    
    results = []
    for test_file in test_files:
        result = run_test(str(test_file))
        results.append(result)
    
    print(f"\n{'=' * 60}")
    print("测试结果汇总")
    print('=' * 60)
    
    success_count = 0
    fail_count = 0
    
    for test_file, success, output in results:
        status = "✓ 通过" if success else "✗ 失败"
        print(f"{status} - {test_file}")
        
        if success:
            success_count += 1
        else:
            fail_count += 1
            if len(output) > 200:
                print(f"  错误信息: {output[:200]}...")
            else:
                print(f"  错误信息: {output}")
    
    print(f"\n总计: {len(results)} 个测试")
    print(f"通过: {success_count} 个")
    print(f"失败: {fail_count} 个")
    
    if fail_count > 0:
        sys.exit(1)


if __name__ == '__main__':
    main()
