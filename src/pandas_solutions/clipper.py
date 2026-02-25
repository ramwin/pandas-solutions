# SPDX-FileCopyrightText: 2025-present Xiang Wang <ramwin@qq.com>
#
# SPDX-License-Identifier: MIT

"""
DataFrame 区间裁剪器模块
用于根据时间/数值区间裁剪 DataFrame 中的数据
"""

import logging
from typing import Union, Optional
import pandas as pd

# 配置日志
logger = logging.getLogger(__name__)


NumericType = Union[int, float]


class IntervalClipper:
    """
    DataFrame 区间裁剪器类

    用于根据指定的时间/数值区间裁剪 DataFrame 中的数据行。
    支持处理跨越区间边界的行，会自动裁剪边界值。

    示例:
        >>> df = pd.DataFrame({
        ...     'name': ['A', 'B', 'C'],
        ...     'start_cycle': [5, 15, 25],
        ...     'end_cycle': [10, 20, 30]
        ... })
        >>> clipper = IntervalClipper()
        >>> result = clipper.clip(df, 'start_cycle', 'end_cycle', 12, 28)
        >>> # 结果: B行裁剪为 start_cycle=15, end_cycle=20
        >>> #       C行裁剪为 start_cycle=25, end_cycle=28
    """

    def __init__(self):
        """初始化裁剪器"""
        self._df: Optional[pd.DataFrame] = None
        self._start_field: Optional[str] = None
        self._end_field: Optional[str] = None
        self._clip_start: Optional[NumericType] = None
        self._clip_end: Optional[NumericType] = None
        logger.info("IntervalClipper 初始化完成")

    def clip(
        self,
        df: pd.DataFrame,
        start_field: str,
        end_field: str,
        start: NumericType,
        end: NumericType
    ) -> pd.DataFrame:
        """
        裁剪 DataFrame，返回与指定区间有交集的行

        对于跨越区间边界的行，会自动裁剪边界值：
        - 如果行的 start_field < start，则将该行的 start_field 设为 start
        - 如果行的 end_field > end，则将该行的 end_field 设为 end

        Args:
            df: 输入的 DataFrame
            start_field: 表示起始位置的字段名
            end_field: 表示结束位置的字段名
            start: 裁剪区间的起始值（包含）
            end: 裁剪区间的结束值（包含）

        Returns:
            pd.DataFrame: 裁剪后的 DataFrame，只包含与区间 [start, end] 有交集的行

        Raises:
            ValueError: 当 DataFrame 缺少必需字段时抛出异常
            ValueError: 当 start >= end 时抛出异常
        """
        # 验证字段存在
        required_cols = {start_field, end_field}
        if not required_cols.issubset(set(df.columns)):
            missing_cols = required_cols - set(df.columns)
            raise ValueError(f"DataFrame 缺少必需字段: {missing_cols}")

        # 验证区间参数
        if start >= end:
            raise ValueError(f"start ({start}) 必须小于 end ({end})")

        # 保存状态
        self._df = df.copy()
        self._start_field = start_field
        self._end_field = end_field
        self._clip_start = start
        self._clip_end = end

        logger.info(f"开始裁剪 DataFrame: 区间 [{start}, {end}], "
                    f"字段 {start_field}/{end_field}")
        logger.info(f"原始数据: {len(df)} 行")

        # 筛选与区间有交集的行
        # 有交集的条件: 行的 start < clip_end 且 行的 end > clip_start
        mask = (df[start_field] < end) & (df[end_field] > start)
        result_df = df[mask].copy()

        filtered_count = len(df) - len(result_df)
        if filtered_count > 0:
            logger.info(f"过滤掉 {filtered_count} 行无交集的数据")

        # 裁剪跨越边界的行
        if len(result_df) > 0:
            # 裁剪起始边界: 如果 start_field < start，设为 start
            start_clipped = result_df[start_field] < start
            if start_clipped.any():
                clip_count = start_clipped.sum()
                result_df.loc[start_clipped, start_field] = start
                logger.info(f"裁剪 {clip_count} 行的起始边界至 {start}")

            # 裁剪结束边界: 如果 end_field > end，设为 end
            end_clipped = result_df[end_field] > end
            if end_clipped.any():
                clip_count = end_clipped.sum()
                result_df.loc[end_clipped, end_field] = end
                logger.info(f"裁剪 {clip_count} 行的结束边界至 {end}")

        logger.info(f"裁剪完成: 返回 {len(result_df)} 行")

        return result_df

    def get_clip_statistics(self) -> dict:
        """
        获取最后一次裁剪的统计信息

        Returns:
            dict: 包含统计信息的字典，如果未执行过裁剪则返回空字典
        """
        if self._df is None:
            return {}

        stats = {
            'original_rows': len(self._df),
            'start_field': self._start_field,
            'end_field': self._end_field,
            'clip_start': self._clip_start,
            'clip_end': self._clip_end,
            'clip_range': self._clip_end - self._clip_start if self._clip_end and self._clip_start else None,
        }

        logger.info(f"裁剪统计信息: {stats}")
        return stats
