#!/usr/bin/env python3

from nav2_simple_commander.robot_navigator import BasicNavigator
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker
from std_msgs.msg import Header, ColorRGBA
import rclpy
import json
import os

def make_pose(x, y, yaw=0.0, frame='map'):
    pose = PoseStamped()
    pose.header.frame_id = frame
    pose.header.stamp = rclpy.time.Time().to_msg()
    pose.pose.position.x = x
    pose.pose.position.y = y
    pose.pose.position.z = 0.0
    pose.pose.orientation.w = 1.0
    return pose

def make_polygon_marker(waypoints, frame='map'):
    marker = Marker()
    marker.header = Header()
    marker.header.frame_id = frame
    marker.type = Marker.LINE_STRIP
    marker.action = Marker.ADD
    marker.id = 42
    marker.scale.x = 0.05  # Line width
    marker.color = ColorRGBA(r=1.0, g=0.5, b=0.0, a=1.0)  # Orange-ish

    marker.pose.orientation.w = 1.0

    for wp in waypoints:
        pt = Point()
        pt.x = wp.pose.position.x
        pt.y = wp.pose.position.y
        pt.z = 0.0
        marker.points.append(pt)

    # Close the polygon (optional)
    if len(waypoints) > 1:
        marker.points.append(marker.points[0])

    return marker

def load_all_waypoints(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    waypoints = []
    for coord_pair in data[2]:  # Use 2nd polygon (index 2)
        x, y = coord_pair
        waypoints.append(make_pose(x, y))
    return waypoints

def main():
    rclpy.init()
    node = rclpy.create_node("waypoint_nav_node")
    navigator = BasicNavigator()
    navigator.waitUntilNav2Active()

    marker_pub = node.create_publisher(Marker, "/waypoint_marker", 10)

    cwd = os.getcwd()
    json_path = os.path.join(cwd, "world_paths.json")
    waypoints = load_all_waypoints(json_path)

    if not waypoints:
        node.get_logger().error("No waypoints loaded.")
        return

    # Publish the polygon as marker in RViz
    marker = make_polygon_marker(waypoints)
    marker_pub.publish(marker)

    print(f"[INFO] Sending {len(waypoints)} waypoints...")
    navigator.followWaypoints(waypoints)

    i = 0
    while not navigator.isTaskComplete():
        rclpy.spin_once(node, timeout_sec=1.0)
        marker_pub.publish(marker)  # Keep marker alive in RViz
        i += 1

    result = navigator.getResult()
    if result == 0:
        print("✅ Successfully reached final waypoint!")
    elif result == 1:
        print("⚠️ Navigation canceled.")
    elif result == 2:
        print("❌ Navigation failed.")
    else:
        print("❓ Unknown result.")

    rclpy.shutdown()

if __name__ == "__main__":
    main()
