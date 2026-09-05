from __future__ import annotations

import unittest

from analysis.exact_robot_cost import GraphEdge, solve_finite_graph_exactly


class ExactFiniteGraphSolverTest(unittest.TestCase):
    def test_finds_global_optimum_instead_of_greedy_looking_path(self) -> None:
        graph = {
            "start": (GraphEdge("cheap_first", 1.0), GraphEdge("costly_first", 3.0)),
            "cheap_first": (GraphEdge("bad_goal", 10.0),),
            "costly_first": (GraphEdge("good_goal", 1.0),),
            "bad_goal": (),
            "good_goal": (),
        }

        result = solve_finite_graph_exactly(
            "start",
            key=lambda state: state,
            is_goal=lambda state: state.endswith("goal"),
            expand=lambda state: graph[state],
        )

        self.assertEqual(result.optimal_cost, 4.0)
        self.assertEqual(result.optimal_goals, ("good_goal",))

    def test_collects_all_distinct_cooptimal_goals(self) -> None:
        graph = {
            "start": (GraphEdge("left", 1.0), GraphEdge("right", 1.5)),
            "left": (GraphEdge("goal_a", 2.0),),
            "right": (GraphEdge("goal_b", 1.5),),
            "goal_a": (),
            "goal_b": (),
        }

        result = solve_finite_graph_exactly(
            "start",
            key=lambda state: state,
            is_goal=lambda state: state.startswith("goal_"),
            expand=lambda state: graph[state],
        )

        self.assertEqual(result.optimal_cost, 3.0)
        self.assertEqual(result.optimal_goals, ("goal_a", "goal_b"))
        self.assertEqual(result.goal_states_encountered, 2)

    def test_cheaper_duplicate_state_replaces_costlier_arrival(self) -> None:
        graph = {
            "start": (GraphEdge("merge", 4.0), GraphEdge("detour", 1.0)),
            "detour": (GraphEdge("merge", 1.0),),
            "merge": (GraphEdge("goal", 1.0),),
            "goal": (),
        }

        result = solve_finite_graph_exactly(
            "start",
            key=lambda state: state,
            is_goal=lambda state: state == "goal",
            expand=lambda state: graph[state],
        )

        self.assertEqual(result.optimal_cost, 3.0)
        self.assertEqual(result.optimal_goals, ("goal",))
        self.assertEqual(result.unique_states_visited, 4)


if __name__ == "__main__":
    unittest.main()
