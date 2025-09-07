#!/usr/bin/env python3
# Blue highlighter trail via RViz markers (no OccupancyGrid)

import math
from typing import List, Optional, Tuple

from geometry_msgs.msg import PoseWithCovarianceStamped, PolygonStamped, Point
from nav_msgs.msg import Odometry
from std_srvs.srv import Empty
from visualization_msgs.msg import Marker, MarkerArray


Point2D = Tuple[float, float]
Pose2D  = Tuple[float, float, float]  # x, y, yaw


def _yaw_from_quat(q) -> float:
    # flat-world yaw
    return math.atan2(2.0 * (q.w*q.z + q.x*q.y), 1.0 - 2.0*(q.y*q.y + q.z*q.z))

def _rot_trans(points_bl: List[Point2D], pose_map: Pose2D) -> List[Point2D]:
    x, y, yaw = pose_map
    c, s = math.cos(yaw), math.sin(yaw)
    return [(c*px - s*py + x, s*px + c*py + y) for (px, py) in points_bl]


class FootprintTrail:
    """
    Publishes a MarkerArray of translucent footprint 'stamps' (TRIANGLE_LIST).
    No path polyline; just a blue highlighter effect along the robot motion.

    start()  -> begin stamping at rate_hz when moved by min_step_m
    stop()   -> stop timer
    reset()  -> clear all stamps in RViz (service: <node_ns>/reset)
    """

    def __init__(self, node,
                 *,
                 frame_id: str = "map",                   # marker frame ("map" if using amcl_pose, "odom" if using odom)
                 base_frame: str = "base_link",
                 pose_topic: str = "/odom",               # set "/amcl_pose" if you prefer AMCL
                 footprint_topic: str = "/global_costmap/published_footprint",
                 output_topic: str = "~/coverage_trail_strip_array",
                 rate_hz: float = 8.0,
                 min_step_m: float = 0.03,
                 reject_jump_m: float = 2.0,
                 # visuals (blue highlighter)
                 fill_rgba = (0.10, 0.55, 1.00, 0.45),    # r,g,b,a (0..1)
                 outline_rgba = (0.10, 0.55, 1.00, 0.95), # outline color/alpha
                 show_outline: bool = True,
                 line_width_m: float = 0.06,
                 z_lift_m: float = 0.05,                  # lift to avoid z-fighting
                 ):
        self.n = node

        # frames & topics
        self.frame_id = frame_id
        self.base_frame = base_frame
        self.rate_hz = float(rate_hz)
        self.min_step_m = float(min_step_m)
        self.reject_jump_m = float(reject_jump_m)

        # style
        self.fill_rgba = tuple(map(float, fill_rgba))
        self.outline_rgba = tuple(map(float, outline_rgba))
        self.show_outline = bool(show_outline)
        self.line_width_m = float(line_width_m)
        self.z_lift_m = float(z_lift_m)

        # state
        self._pose: Optional[Pose2D] = None
        self._last_pose: Optional[Pose2D] = None
        self._foot_pts: Optional[List[Point2D]] = None      # footprint polygon as received
        self._foot_src_frame: Optional[str] = None          # frame of incoming footprint
        self._next_id: int = 1  # marker id counter (id=0 reserved for special use if needed)
        self._timer = None

        # pub/sub
        self._pub = self.n.create_publisher(MarkerArray, output_topic, 3)

        if "amcl_pose" in pose_topic:
            self._pose_sub = self.n.create_subscription(PoseWithCovarianceStamped, pose_topic, self._on_pose_amcl, 25)
        else:
            self._pose_sub = self.n.create_subscription(Odometry, pose_topic, self._on_pose_odom, 50)

        self._fp_sub = self.n.create_subscription(PolygonStamped, footprint_topic, self._on_footprint, 10)

        # reset service
        self._srv = self.n.create_service(Empty, "reset", self._on_reset)

    # ---------- lifecycle ----------
    def start(self):
        if self._timer is None and self.rate_hz > 0.0:
            self._timer = self.n.create_timer(1.0 / self.rate_hz, self._tick)
            self.n.get_logger().info("[TrailMarkers] started")

    def stop(self):
        if self._timer:
            self._timer.cancel()
            self._timer = None
            self.n.get_logger().info("[TrailMarkers] stopped")

    def reset(self):
        # publish DELETEALL
        ma = MarkerArray()
        m = Marker(); m.action = Marker.DELETEALL
        ma.markers.append(m)
        self._pub.publish(ma)
        self._next_id = 1

    # ---------- callbacks ----------
    def _on_pose_amcl(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose.position; q = msg.pose.pose.orientation
        self._pose = (float(p.x), float(p.y), float(_yaw_from_quat(q)))

    def _on_pose_odom(self, msg: Odometry):
        p = msg.pose.pose.position; q = msg.pose.pose.orientation
        self._pose = (float(p.x), float(p.y), float(_yaw_from_quat(q)))

    def _on_footprint(self, msg: PolygonStamped):
        pts = [(pt.x, pt.y) for pt in msg.polygon.points]
        if len(pts) >= 3:
            self._foot_pts = pts
            self._foot_src_frame = msg.header.frame_id or self.base_frame

    def _on_reset(self, req, res):
        self.reset()
        return res

    # ---------- main loop ----------
    def _tick(self):
        if self._pose is None:
            return

        # movement gating
        if self._last_pose is not None:
            dx = math.hypot(self._pose[0] - self._last_pose[0], self._pose[1] - self._last_pose[1])
            if dx < self.min_step_m:
                return
            if dx > self.reject_jump_m:
                # likely relocalization jump: don't smear
                self._last_pose = self._pose
                return
        self._last_pose = self._pose

        # choose world-frame footprint polygon
        poly_world = None
        if self._foot_pts is not None and self._foot_src_frame:
            if self._foot_src_frame == self.base_frame:
                # footprint in base_link → rotate+translate with current pose
                poly_world = _rot_trans(self._foot_pts, self._pose)
            elif self._foot_src_frame == self.frame_id:
                # already in our marker frame (map/odom) → use as-is
                poly_world = self._foot_pts

        if poly_world is None:
            # simple square fallback in base frame, then place by pose
            s = 0.25  # half side → 0.5 m square
            poly_world = _rot_trans([( s, s), ( s,-s), (-s,-s), (-s, s)], self._pose)

        self._publish_stamp(poly_world)

    # ---------- marker helpers ----------
    def _publish_stamp(self, poly_xy: List[Point2D]):
        ma = MarkerArray()

        # 1) Filled polygon (TRIANGLE_LIST) with simple fan triangulation
        fill = Marker()
        fill.header.frame_id = self.frame_id
        fill.header.stamp = self.n.get_clock().now().to_msg()
        fill.ns = "trail_fill"
        fill.id = self._next_id; self._next_id += 1
        fill.type = Marker.TRIANGLE_LIST
        fill.action = Marker.ADD
        fill.pose.orientation.w = 1.0
        fill.scale.x = fill.scale.y = fill.scale.z = 1.0
        r, g, b, a = self.fill_rgba
        fill.color.r = r; fill.color.g = g; fill.color.b = b; fill.color.a = a
        fill.lifetime.sec = 0  # persistent

        if len(poly_xy) >= 3:
            p0 = Point(x=poly_xy[0][0], y=poly_xy[0][1], z=self.z_lift_m)
            for i in range(1, len(poly_xy)-1):
                p1 = Point(x=poly_xy[i][0],   y=poly_xy[i][1],   z=self.z_lift_m)
                p2 = Point(x=poly_xy[i+1][0], y=poly_xy[i+1][1], z=self.z_lift_m)
                fill.points.extend([p0, p1, p2])

        ma.markers.append(fill)

        # 2) Outline (LINE_STRIP), optional
        if self.show_outline and len(poly_xy) >= 2:
            out = Marker()
            out.header.frame_id = self.frame_id
            out.header.stamp = fill.header.stamp
            out.ns = "trail_outline"
            out.id = self._next_id; self._next_id += 1
            out.type = Marker.LINE_STRIP
            out.action = Marker.ADD
            out.pose.orientation.w = 1.0
            out.scale.x = self.line_width_m
            r, g, b, a = self.outline_rgba
            out.color.r = r; out.color.g = g; out.color.b = b; out.color.a = a
            for (x, y) in poly_xy + [poly_xy[0]]:
                out.points.append(Point(x=x, y=y, z=self.z_lift_m + 0.005))
            out.lifetime.sec = 0
            ma.markers.append(out)

        self._pub.publish(ma)
