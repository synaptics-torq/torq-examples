# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright © 2026 Synaptics Incorporated.

# Re-export the shared frame annotator used by the object detection demo.
from .draw import annotate_frame

__all__ = ["annotate_frame"]