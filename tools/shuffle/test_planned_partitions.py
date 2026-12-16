#
# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import unittest
from unittest.mock import MagicMock

from planned_partitions import _INITIAL, planned_query


class PlannedQueryTest(unittest.TestCase):
    def setUp(self):
        self.session = MagicMock()
        self.options = {"spark.sql.shuffle.partitions": "200"}
        self.session.conf.get.side_effect = self.options.get
        self.session.conf.set.side_effect = self.options.__setitem__
        self.session.conf.unset.side_effect = self.options.pop
        self.planner = self.session.sparkContext._jvm.org.apache.spark.sql.rapids.tools.PlannedPartitions

    def test_identical_text_always_consults_current_frame(self):
        self.planner.initial.side_effect = [32, 61, 200]
        for expected in (32, 61, 200):
            with planned_query(self.session, "SELECT k FROM t") as (_, count):
                self.assertEqual(expected, count)
                self.assertEqual(int(self.options.get(_INITIAL, 200)), expected)
            self.assertNotIn(_INITIAL, self.options)
        self.assertEqual(self.session.sql.call_count, 3)
        self.assertEqual(self.planner.initial.call_count, 3)
        self.session.sql.return_value.collect.assert_not_called()

    def test_action_failure_restores_explicit_value(self):
        self.options[_INITIAL] = "128"
        self.planner.initial.return_value = 40
        with self.assertRaises(RuntimeError):
            with planned_query(self.session, "SELECT 1"):
                self.assertEqual(self.options[_INITIAL], "40")
                raise RuntimeError("failed")
        self.assertEqual(self.options[_INITIAL], "128")
        self.session.sql.assert_called_once()

    def test_unknown_plan_preserves_configuration(self):
        self.planner.initial.side_effect = RuntimeError("unsupported")
        with self.assertLogs("planned_partitions", level="WARNING"):
            with planned_query(self.session, "SELECT 1") as (_, count):
                self.assertEqual(count, 200)
        self.session.conf.set.assert_not_called()
        self.session.conf.unset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
