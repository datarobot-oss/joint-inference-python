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

"""The JointFM 1 model interpreter.

Everything that reads a JointFM 1 checkpoint and turns a canonical request into
a distribution: the network, its loader, and the serving backend the
``jointfm-1`` entry point registers (:mod:`.backend`). It imports only
:mod:`jointfm_inference.interface` from the rest of the package.
"""

from typing import Final

JOINTFM_1_GENERATION: Final = "jointfm-1"
"""The checkpoint generation marker of JointFM 1 exports."""
