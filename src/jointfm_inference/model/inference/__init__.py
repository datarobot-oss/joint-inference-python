# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serving a loaded checkpoint on the interpreter of its generation.

- ``session``: ``JointFMInferenceSession``, the entry point.
- ``backend_registry``: resolves a checkpoint generation marker to the
  ``ServingBackend`` an installed interpreter registers.
- ``checkpoint``: loads a checkpoint file through that backend.
- ``capacity_envelope``: the checkpoint metadata the health payload reports.

The contract the interpreters implement lives in
:mod:`jointfm_inference.interface`; no interpreter is imported here.
"""

from .backend_registry import (
    INFERENCE_BACKEND_ENTRY_POINT_GROUP,
    UnregisteredGenerationError,
    registered_generations,
    resolve_serving_backend,
)
from .capacity_envelope import CapacityEnvelope
from .session import DEFAULT_INFERENCE_PRECISION, JointFMInferenceSession

__all__ = [
    "DEFAULT_INFERENCE_PRECISION",
    "INFERENCE_BACKEND_ENTRY_POINT_GROUP",
    "CapacityEnvelope",
    "JointFMInferenceSession",
    "UnregisteredGenerationError",
    "registered_generations",
    "resolve_serving_backend",
]
