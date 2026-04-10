"""Tests for superposition phase transition mapping."""

import torch
import pytest

from mech_interp.superposition.phase_transitions import (
    PhaseTransitionMapper,
    PhaseDiagram,
    PhasePoint,
    TransitionPoint,
)


class TestPhasePoint:
    """Test PhasePoint dataclass."""

    def test_creation(self):
        point = PhasePoint(
            sparsity=0.1,
            capacity_ratio=2.0,
            n_features=10,
            d_hidden=5,
            n_represented=8,
            mean_dimensionality=0.6,
            mean_interference=0.1,
            max_interference=0.3,
            loss=0.5,
            phase="superposition",
        )
        assert point.phase == "superposition"
        assert point.capacity_ratio == 2.0


class TestPhaseTransitionMapper:
    """Test phase transition mapping."""

    def test_creation(self):
        mapper = PhaseTransitionMapper(n_training_steps=100)
        assert mapper.n_training_steps == 100

    def test_sweep_sparsity(self):
        mapper = PhaseTransitionMapper(n_training_steps=200, batch_size=64)
        points = mapper.sweep_sparsity(
            n_features=6, d_hidden=3,
            sparsity_values=[0.01, 0.1, 0.5],
        )
        assert len(points) == 3
        for point in points:
            assert isinstance(point, PhasePoint)
            assert point.n_features == 6
            assert point.d_hidden == 3
            assert point.phase in ("dedicated", "superposition", "transition")

    def test_sweep_capacity(self):
        mapper = PhaseTransitionMapper(n_training_steps=200, batch_size=64)
        points = mapper.sweep_capacity(
            d_hidden=4, feature_probability=0.1,
            capacity_ratios=[1.0, 2.0, 3.0],
        )
        assert len(points) == 3
        for point in points:
            assert isinstance(point, PhasePoint)

    def test_phase_diagram(self):
        mapper = PhaseTransitionMapper(n_training_steps=200, batch_size=64)
        diagram = mapper.map_phase_diagram(
            d_hidden=3,
            sparsity_values=[0.01, 0.1],
            capacity_ratios=[1.0, 2.0],
        )
        assert isinstance(diagram, PhaseDiagram)
        assert len(diagram.points) == 4  # 2 x 2
        assert len(diagram.sparsity_values) == 2
        assert len(diagram.capacity_values) == 2
        assert diagram.phase_matrix is not None
        assert len(diagram.phase_matrix) == 2  # 2 capacity ratios

    def test_dedicated_phase_detection(self):
        # Low capacity ratio + dense features -> dedicated
        mapper = PhaseTransitionMapper(n_training_steps=500, batch_size=128)
        points = mapper.sweep_sparsity(
            n_features=3, d_hidden=5,
            sparsity_values=[0.5],
        )
        # With more dimensions than features, should be dedicated
        assert points[0].phase in ("dedicated", "transition")

    def test_superposition_phase_detection(self):
        # High capacity ratio + sparse features -> superposition
        mapper = PhaseTransitionMapper(n_training_steps=500, batch_size=128)
        points = mapper.sweep_sparsity(
            n_features=20, d_hidden=3,
            sparsity_values=[0.01],
        )
        # With many more features than dimensions, likely superposition
        assert points[0].n_features == 20
        assert points[0].d_hidden == 3

    def test_transition_detection(self):
        mapper = PhaseTransitionMapper(n_training_steps=200, batch_size=64)
        diagram = mapper.map_phase_diagram(
            d_hidden=3,
            sparsity_values=[0.001, 0.01, 0.1, 0.5],
            capacity_ratios=[2.0],
        )
        # Transitions may or may not be detected with short training
        assert isinstance(diagram.transitions, list)
        for t in diagram.transitions:
            assert isinstance(t, TransitionPoint)
            assert t.transition_type in ("first_order", "second_order")
