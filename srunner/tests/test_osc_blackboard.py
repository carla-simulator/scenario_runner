#!/usr/bin/env python

# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
Unit tests for the blackboard and criteria handling of the OpenSCENARIO 1.x support
"""

import glob
import importlib
import os
import re
import sys
from unittest import TestCase, mock

import py_trees

try:
    importlib.import_module("agents.navigation.constant_velocity_agent")
except ImportError:
    # The CARLA mocks used by the unit tests do not provide this module
    sys.modules["agents.navigation.constant_velocity_agent"] = mock.MagicMock()

from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import OSCStartEndCondition
from srunner.scenariomanager.timer import GameTime
from srunner.scenarios.open_scenario import StoryElementStatusToBlackboard
from srunner.tools import openscenario_parser


class TestOpenScenarioBlackboard(TestCase):
    """
    Test class for the OpenSCENARIO behaviors sharing data through the blackboard
    """

    def setUp(self):
        py_trees.blackboard.Blackboard.clear()

    def test_oneshot_with_unused_name(self):
        """
        A name that is not on the blackboard yet is accepted, and the behavior runs once
        """
        action = py_trees.behaviours.Success("Action")
        behavior = openscenario_parser.oneshot_with_check("Story>Maneuver>Action", action)
        behavior.tick_once()
        self.assertEqual(behavior.status, py_trees.common.Status.SUCCESS)

    def test_story_element_state_condition(self):
        """
        The condition keeps running until the story element reaches the requested state
        """
        with mock.patch.object(GameTime, "get_time", return_value=1.0):
            element = StoryElementStatusToBlackboard(py_trees.behaviours.Success("Action"), "action", "Action")
            for rule in ["START", "END"]:
                condition = OSCStartEndCondition("action", "Action", rule)
                condition.tick_once()
                self.assertEqual(condition.status, py_trees.common.Status.RUNNING)

                element.tick_once()
                condition.tick_once()
                self.assertEqual(condition.status, py_trees.common.Status.SUCCESS)
                py_trees.blackboard.Blackboard.clear()

    def test_criteria_of_examples_are_available(self):
        """
        Every 'criteria_*' condition of the example scenarios maps to a criterion atomic
        """
        examples = os.path.join(os.path.dirname(__file__), "..", "osc_examples", "*.xosc")
        names = set()
        for filename in glob.glob(examples):
            with open(filename, encoding="utf-8") as xosc_file:
                names.update(re.findall(r'"criteria_(\w+)"', xosc_file.read()))

        self.assertTrue(names)
        self.assertEqual([name for name in sorted(names) if not hasattr(openscenario_parser, name)], [])
