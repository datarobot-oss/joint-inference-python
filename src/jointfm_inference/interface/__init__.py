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

"""The contract between the server and a model interpreter.

A model interpreter turns one generation's checkpoint into answers: it loads
the checkpoint and runs canonical requests against it. The server owns
everything else, from settings to the wire schema. This package is the only
part of ``jointfm_inference`` an interpreter may import, and it imports nothing
else from ``jointfm_inference`` itself:

- ``contract``: the protocols an interpreter implements (``ServingBackend``,
  ``InferenceBackend``, the distribution results) and the canonical request.
- ``conditions``: conditioning requests and the read-outs that answer them.
- ``bounds``: sample bounds and the error for bounds draws cannot meet.
- ``sample``: ``CanonicalSample`` and its vocabulary.
- ``checkpoint``: the checkpoint file format every generation shares.
- ``time_index``: the time-index contract a checkpoint records.
- ``precision`` and ``timing``: autocast dtypes and stage timing.
"""
