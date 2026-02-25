# SPDX-FileCopyrightText: 2025-present Xiang Wang <ramwin@qq.com>
#
# SPDX-License-Identifier: MIT

"""
IntervalClipper 测试模块
"""

import unittest
import pandas as pd
from pandas_solutions.clipper import IntervalClipper


class TestIntervalClipper(unittest.TestCase):
    """IntervalClipper 的测试用例"""

    def setUp(self):
        """设置测试数据"""
        self.clipper = IntervalClipper()
        
        # 基础测试数据
        self.base_df = pd.DataFrame({
            'name': ['A', 'B', 'C', 'D', 'E'],
            'start_cycle': [5, 15, 25, 35, 45],
            'end_cycle': [10, 20, 30, 40, 50],
        })

    def test_clip_no_boundary_cross(self):
        """测试不跨越边界的情况"""
        # B行 [15, 20] 完全在 [12, 28] 内
        result = self.clipper.clip(
            self.base_df, 'start_cycle', 'end_cycle', 12, 28
        )
        
        self.assertEqual(len(result), 2)  # B行和C行
        self.assertListEqual(list(result['name']), ['B', 'C'])
        # 边界未被裁剪
        self.assertEqual(result.iloc[0]['start_cycle'], 15)
        self.assertEqual(result.iloc[0]['end_cycle'], 20)

    def test_clip_with_start_boundary_cross(self):
        """测试跨越起始边界的情况"""
        # A行 [5, 10] 跨越 start=8，应该裁剪为 [8, 10]
        result = self.clipper.clip(
            self.base_df, 'start_cycle', 'end_cycle', 8, 12
        )
        
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]['name'], 'A')
        # start 被裁剪
        self.assertEqual(result.iloc[0]['start_cycle'], 8)
        self.assertEqual(result.iloc[0]['end_cycle'], 10)

    def test_clip_with_end_boundary_cross(self):
        """测试跨越结束边界的情况"""
        # C行 [25, 30] 跨越 end=28，应该裁剪为 [25, 28]
        result = self.clipper.clip(
            self.base_df, 'start_cycle', 'end_cycle', 22, 28
        )
        
        self.assertEqual(len(result), 1)  # 只有C行有交集
        c_row = result[result['name'] == 'C'].iloc[0]
        # end 被裁剪
        self.assertEqual(c_row['start_cycle'], 25)
        self.assertEqual(c_row['end_cycle'], 28)

    def test_clip_with_both_boundary_cross(self):
        """测试同时跨越两边边界的情况"""
        # 创建一个跨越两个边界的行
        df = pd.DataFrame({
            'name': ['span_all'],
            'start_cycle': [10],
            'end_cycle': [50],
        })
        
        result = self.clipper.clip(
            df, 'start_cycle', 'end_cycle', 20, 30
        )
        
        self.assertEqual(len(result), 1)
        # 两边都被裁剪
        self.assertEqual(result.iloc[0]['start_cycle'], 20)
        self.assertEqual(result.iloc[0]['end_cycle'], 30)

    def test_clip_no_overlap(self):
        """测试无交集的情况"""
        result = self.clipper.clip(
            self.base_df, 'start_cycle', 'end_cycle', 100, 200
        )
        
        self.assertEqual(len(result), 0)

    def test_clip_exact_boundary(self):
        """测试恰好在边界的情况"""
        # 区间 [10, 15]，A行结束于10，B行开始于15
        # 有交集的条件是 start < end_clip AND end > start_clip
        # A: start=5 < 15 AND end=10 > 10? 不，10 不大于 10
        result = self.clipper.clip(
            self.base_df, 'start_cycle', 'end_cycle', 10, 15
        )
        
        # A行 [5, 10] 与 [10, 15] 在 10 处接触，但无交集（end=10 不大于 start_clip=10）
        self.assertEqual(len(result), 0)

    def test_clip_with_open_interval(self):
        """测试开区间边界情况"""
        # 稍微调整，使有交集
        result = self.clipper.clip(
            self.base_df, 'start_cycle', 'end_cycle', 9, 16
        )
        
        # A行 [5, 10] 与 [9, 16] 有交集 [9, 10]
        # B行 [15, 20] 与 [9, 16] 有交集 [15, 16]
        self.assertEqual(len(result), 2)
        a_row = result[result['name'] == 'A'].iloc[0]
        self.assertEqual(a_row['start_cycle'], 9)  # 被裁剪
        self.assertEqual(a_row['end_cycle'], 10)
        b_row = result[result['name'] == 'B'].iloc[0]
        self.assertEqual(b_row['start_cycle'], 15)
        self.assertEqual(b_row['end_cycle'], 16)  # 被裁剪

    def test_clip_multiple_rows_clip(self):
        """测试多行同时被裁剪"""
        df = pd.DataFrame({
            'name': ['A', 'B', 'C'],
            'start': [5, 15, 25],
            'end': [30, 35, 40],
        })
        
        result = self.clipper.clip(df, 'start', 'end', 20, 25)
        
        # 交集判断: start < 25 AND end > 20
        # A行 [5, 30]: 5 < 25 (T) AND 30 > 20 (T) -> 有交集
        # B行 [15, 35]: 15 < 25 (T) AND 35 > 20 (T) -> 有交集  
        # C行 [25, 40]: 25 < 25 (F) AND 40 > 20 (T) -> 无交集（start=25 不小于 end=25）
        self.assertEqual(len(result), 2)
        # A行 [5, 30] -> [20, 25]
        self.assertEqual(result.iloc[0]['start'], 20)
        self.assertEqual(result.iloc[0]['end'], 25)
        # B行 [15, 35] -> [20, 25]
        self.assertEqual(result.iloc[1]['start'], 20)
        self.assertEqual(result.iloc[1]['end'], 25)

    def test_missing_columns(self):
        """测试缺少字段时抛出异常"""
        with self.assertRaises(ValueError) as context:
            self.clipper.clip(
                self.base_df, 'nonexistent_start', 'end_cycle', 10, 20
            )
        self.assertIn('nonexistent_start', str(context.exception))

    def test_invalid_range(self):
        """测试无效区间参数"""
        with self.assertRaises(ValueError) as context:
            self.clipper.clip(
                self.base_df, 'start_cycle', 'end_cycle', 20, 10
            )
        self.assertIn('必须小于', str(context.exception))

        with self.assertRaises(ValueError):
            self.clipper.clip(
                self.base_df, 'start_cycle', 'end_cycle', 10, 10
            )

    def test_get_statistics(self):
        """测试获取统计信息"""
        self.clipper.clip(
            self.base_df, 'start_cycle', 'end_cycle', 10, 30
        )
        
        stats = self.clipper.get_clip_statistics()
        
        self.assertEqual(stats['original_rows'], 5)
        self.assertEqual(stats['start_field'], 'start_cycle')
        self.assertEqual(stats['end_field'], 'end_cycle')
        self.assertEqual(stats['clip_start'], 10)
        self.assertEqual(stats['clip_end'], 30)
        self.assertEqual(stats['clip_range'], 20)

    def test_get_statistics_before_clip(self):
        """测试裁剪前获取统计信息"""
        stats = self.clipper.get_clip_statistics()
        self.assertEqual(stats, {})

    def test_with_float_values(self):
        """测试浮点数值"""
        df = pd.DataFrame({
            'name': ['A', 'B'],
            'start_time': [1.5, 5.5],
            'end_time': [3.5, 7.5],
        })
        
        result = self.clipper.clip(df, 'start_time', 'end_time', 2.0, 6.0)
        
        self.assertEqual(len(result), 2)
        # A行 [1.5, 3.5] -> [2.0, 3.5]
        self.assertAlmostEqual(result.iloc[0]['start_time'], 2.0)
        # B行 [5.5, 7.5] -> [5.5, 6.0]
        self.assertAlmostEqual(result.iloc[1]['end_time'], 6.0)

    def test_does_not_modify_original(self):
        """测试不修改原始 DataFrame"""
        original_start = self.base_df['start_cycle'].copy()
        original_end = self.base_df['end_cycle'].copy()
        
        self.clipper.clip(
            self.base_df, 'start_cycle', 'end_cycle', 8, 12
        )
        
        # 验证原始数据未被修改
        pd.testing.assert_series_equal(
            self.base_df['start_cycle'], original_start
        )
        pd.testing.assert_series_equal(
            self.base_df['end_cycle'], original_end
        )


if __name__ == '__main__':
    unittest.main()
