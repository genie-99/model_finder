import unittest

from model_finder.agents.requirement import next_requirement_question
from model_finder.schemas import PendingQuestion, Requirement, Task


class RequirementQuestionTest(unittest.TestCase):
    def test_blank_goal_asks_for_the_task_even_with_a_known_language(self):
        for goal in (None, "", "   "):
            with self.subTest(goal=goal):
                requirement = Requirement(task=Task(goal=goal), language=["한국어"])
                question = next_requirement_question(requirement)

                self.assertIsInstance(question, PendingQuestion)
                self.assertEqual(question.requirement_ref, "task.goal")
                self.assertTrue(question.text.strip())

    def test_known_goal_needs_no_goal_question_even_without_a_language(self):
        requirement = Requirement(task=Task(goal="회의록을 세 문장으로 요약"))
        self.assertIsNone(next_requirement_question(requirement))
