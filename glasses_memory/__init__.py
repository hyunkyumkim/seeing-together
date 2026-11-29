"""Glasses side of the shared memory.

Frames from the RayNeo X3 Pro (640x480, same stream as stream-test) are turned
into observations in the Go2 scene graph (``memory_unmerge``):

    desk anchor tags (2 per desk, 15 cm)  ->  glasses camera pose in the map
    object tag (10 cm, one per object)    ->  object position in the map
    position + anchors in view            ->  desk the object is on
    -> Observation(observer_id="glasses") ->  scene graph, move_object() if the desk changed
"""

from .writer import GlassesMemoryWriter, TagMap

__all__ = ["GlassesMemoryWriter", "TagMap"]
