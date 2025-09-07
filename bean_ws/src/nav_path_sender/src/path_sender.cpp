// src/path_sender_nav_to_pose_seq.cpp
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>

#include <json/json.h>
#include <fstream>
#include <string>
#include <vector>
#include <cmath>
#include <optional>

using NavigateToPose = nav2_msgs::action::NavigateToPose;

// ---------- yaw helpers ----------
static double normalizeYaw(double yaw) {
  double r = std::remainder(yaw, 2 * M_PI);             // [-pi, pi)
  if (std::fabs(std::fabs(r) - M_PI) < 1e-4) {          // nudge off ±pi
    r = std::copysign(M_PI - 1e-4, r);
  }
  return r;
}

static geometry_msgs::msg::Quaternion yawToQuat(double yaw) {
  geometry_msgs::msg::Quaternion q;
  const double h = 0.5 * yaw;
  q.x = 0.0; q.y = 0.0;
  q.z = std::sin(h);
  q.w = std::cos(h);
  return q;
}

static double quatToYaw(const geometry_msgs::msg::Quaternion& q) {
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y),
                    1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

static double headingBetween(double x1, double y1, double x2, double y2) {
  return std::atan2(y2 - y1, x2 - x1);
}

// ---------- JSON reader ----------
class JsonReader {
public:
  bool read(const std::string& filename) {
    std::ifstream f(filename);
    if (!f.is_open()) { err_ = "Cannot open: " + filename; return false; }
    Json::CharReaderBuilder b; std::string e;
    if (!Json::parseFromStream(b, f, &root_, &e)) { err_ = "Parse error: " + e; return false; }
    return true;
  }
  const Json::Value& root() const { return root_; }
  const std::string& error() const { return err_; }
private:
  Json::Value root_;
  std::string err_;
};

// ---------- Sequencer with yaw-error debug ----------
class NavToPoseSequencer : public rclcpp::Node {
public:
  NavToPoseSequencer() : Node("nav_to_pose_sequencer")
  {
    // core params
    declare_parameter<std::string>("json_file", "world_paths.json");
    declare_parameter<int>("region_index", 0);
    declare_parameter<bool>("face_next_if_no_theta", true);
    declare_parameter<int>("start_index", 0);
    declare_parameter<bool>("stop_on_failure", true);
    declare_parameter<std::string>("frame_id", "map");
    declare_parameter<bool>("theta_in_degrees", false);  // optional toggle

    // debug params
    declare_parameter<bool>("debug_yaw_error", true);
    declare_parameter<double>("debug_rate_hz", 5.0);

    // pubs/clients
    client_ = rclcpp_action::create_client<NavigateToPose>(this, "navigate_to_pose");
    dbg_pub_ = create_publisher<nav_msgs::msg::Path>("planned_path_seq", 10);

    // debug subscribers (lazy-used)
    sub_amcl_ = create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
      "/amcl_pose", 10,
      [this](const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg){
        last_robot_yaw_ = normalizeYaw(quatToYaw(msg->pose.pose.orientation));
        last_robot_src_ = "amcl";
      }
    );
    sub_odom_ = create_subscription<nav_msgs::msg::Odometry>(
      "/odom", 10,
      [this](const nav_msgs::msg::Odometry::SharedPtr msg){
        // only backfill if AMCL isn’t publishing
        if (last_robot_src_ != "amcl") {
          last_robot_yaw_ = normalizeYaw(quatToYaw(msg->pose.pose.orientation));
          last_robot_src_ = "odom";
        }
      }
    );
    sub_cmd_ = create_subscription<geometry_msgs::msg::Twist>(
      "/cmd_vel", 10,
      [this](const geometry_msgs::msg::Twist::SharedPtr msg){
        last_cmd_wz_ = msg->angular.z;
      }
    );

    // wait for action server
    while (!client_->wait_for_action_server(std::chrono::seconds(2))) {
      RCLCPP_INFO(get_logger(), "Waiting for navigate_to_pose...");
    }

    // Read JSON
    std::string file; get_parameter("json_file", file);
    JsonReader jr;
    if (!jr.read(file)) { RCLCPP_FATAL(get_logger(), "%s", jr.error().c_str()); return; }

    // Build full path
    build_all_poses(jr.root(), path_);
    if (path_.empty()) { RCLCPP_FATAL(get_logger(), "No poses parsed from JSON"); return; }

    // Publish debug path
    nav_msgs::msg::Path dbg; dbg.header.frame_id = path_[0].header.frame_id; dbg.header.stamp = now(); dbg.poses = path_;
    dbg_pub_->publish(dbg);

    // Start index clamp
    int start_index; get_parameter("start_index", start_index);
    if (start_index < 0) start_index = 0;
    if (start_index >= static_cast<int>(path_.size())) start_index = static_cast<int>(path_.size()) - 1;
    idx_ = start_index;

    get_parameter("stop_on_failure", stop_on_failure_);

    // start yaw-error reporter if enabled
    bool dbg_on; double dbg_rate;
    get_parameter("debug_yaw_error", dbg_on);
    get_parameter("debug_rate_hz", dbg_rate);
    if (dbg_on && dbg_rate > 0.0) {
      auto period = std::chrono::duration<double>(1.0 / dbg_rate);
      dbg_timer_ = create_wall_timer(
        std::chrono::duration_cast<std::chrono::nanoseconds>(period),
        std::bind(&NavToPoseSequencer::report_yaw_error, this)
      );
    }

    RCLCPP_INFO(get_logger(), "Starting sequential NavigateToPose from index %d of %zu points", idx_, path_.size());
    send_next();
  }

private:
  // core
  rclcpp_action::Client<NavigateToPose>::SharedPtr client_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr dbg_pub_;
  std::vector<geometry_msgs::msg::PoseStamped> path_;
  int idx_{0};
  bool stop_on_failure_{true};

  // debug state
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr sub_amcl_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr sub_odom_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr sub_cmd_;
  rclcpp::TimerBase::SharedPtr dbg_timer_;

  std::optional<double> last_robot_yaw_;
  std::string last_robot_src_{"none"};
  std::optional<double> current_goal_yaw_;
  double last_cmd_wz_{0.0};

  void report_yaw_error() {
    if (!current_goal_yaw_.has_value() || !last_robot_yaw_.has_value()) return;
    const double err = normalizeYaw(*current_goal_yaw_ - *last_robot_yaw_);
    RCLCPP_INFO_THROTTLE(
      get_logger(), *get_clock(), 200 /*ms*/,
      "[yaw dbg] src=%s  robot_yaw=%.3f  goal_yaw=%.3f  err=%.3f rad (%.1f°)  cmd_wz=%.3f",
      last_robot_src_.c_str(),
      *last_robot_yaw_, *current_goal_yaw_,
      err, err * 180.0 / M_PI, last_cmd_wz_);
  }

  void build_all_poses(const Json::Value& root, std::vector<geometry_msgs::msg::PoseStamped>& out) {
    bool face_next; int region_idx; std::string frame_id; bool deg_mode;
    get_parameter("face_next_if_no_theta", face_next);
    get_parameter("region_index", region_idx);
    get_parameter("frame_id", frame_id);
    get_parameter("theta_in_degrees", deg_mode);

    Json::Value points;
    if (root.isArray() && root.size() > 0 && root[0].isObject()
        && root[0].isMember("points") && root[0]["points"].isArray())
    {
      if (region_idx < 0 || region_idx >= static_cast<int>(root.size())) region_idx = 0;
      points = root[region_idx]["points"];
    } else if (root.isArray() && root.size() > 0 && root[0].isArray()) {
      points = root;
    } else {
      RCLCPP_ERROR(get_logger(), "Unrecognized JSON shape"); return;
    }

    out.clear(); out.reserve(points.size());
    for (Json::ArrayIndex i = 0; i < points.size(); ++i) {
      const auto& p = points[i];
      if (!p.isArray() || p.size() < 2) continue;

      const double x = p[0].asDouble();
      const double y = p[1].asDouble();
      double yaw = 0.0;

      // 1) Use θ if provided
      if (p.size() >= 3 && p[2].isNumeric()) {
        double theta_in = p[2].asDouble();
        if (deg_mode) {
          yaw = theta_in * M_PI / 180.0;
        } else {
          // Heuristic: if it looks like degrees, convert automatically
          if (std::fabs(theta_in) > 3.4 && std::fabs(theta_in) <= 360.0) {
            RCLCPP_WARN_ONCE(get_logger(), "Some θ values look like degrees; converting to radians.");
            yaw = theta_in * M_PI / 180.0;
          } else {
            yaw = theta_in;
          }
        }
      }
      // 2) Otherwise face next point if requested
      else if (face_next && (i + 1) < points.size() &&
               points[i+1].isArray() && points[i+1].size() >= 2)
      {
        yaw = headingBetween(x, y, points[i+1][0].asDouble(), points[i+1][1].asDouble());
      }
      // 3) Otherwise (e.g., last point), face along incoming segment if available
      else if (i > 0 && points[i-1].isArray() && points[i-1].size() >= 2) {
        yaw = headingBetween(points[i-1][0].asDouble(), points[i-1][1].asDouble(), x, y);
      } else {
        yaw = 0.0;
      }

      yaw = normalizeYaw(yaw);

      geometry_msgs::msg::PoseStamped ps;
      ps.header.frame_id = frame_id;
      ps.header.stamp = now();
      ps.pose.position.x = x;
      ps.pose.position.y = y;
      ps.pose.position.z = 0.0;
      ps.pose.orientation = yawToQuat(yaw);

      // per-pose debug
      const double yaw_back = normalizeYaw(quatToYaw(ps.pose.orientation));
      RCLCPP_INFO(get_logger(),
        "idx=%u x=%.3f y=%.3f | yaw=%.3f rad (%.1f deg) | z=%.4f w=%.4f | decoded=%.3f",
        static_cast<unsigned>(i), x, y, yaw, yaw * 180.0 / M_PI,
        ps.pose.orientation.z, ps.pose.orientation.w, yaw_back);

      out.push_back(ps);
    }
  }

  void send_next() {
    if (idx_ >= static_cast<int>(path_.size())) {
      RCLCPP_INFO(get_logger(), "All goals sent and completed.");
      current_goal_yaw_.reset();
      return;
    }

    NavigateToPose::Goal goal; goal.pose = path_[idx_];
    current_goal_yaw_ = normalizeYaw(quatToYaw(goal.pose.pose.orientation));   // <-- for yaw tap

    auto opts = rclcpp_action::Client<NavigateToPose>::SendGoalOptions{};
    opts.goal_response_callback = [this](auto handle){
      if (!handle) RCLCPP_ERROR(get_logger(), "Goal %d rejected", idx_);
      else RCLCPP_INFO(get_logger(), "Goal %d accepted", idx_);
    };
    opts.result_callback = [this](const auto& result){
      RCLCPP_INFO(get_logger(), "Goal %d finished with status: %d", idx_, static_cast<int>(result.code));
      const bool ok = (result.code == rclcpp_action::ResultCode::SUCCEEDED);
      if (!ok && stop_on_failure_) {
        RCLCPP_WARN(get_logger(), "Stopping on failure (idx=%d).", idx_);
        return;
      }
      ++idx_;
      send_next();  // chain next goal
    };

    RCLCPP_INFO(get_logger(), "Sending goal %d/%zu (x=%.3f, y=%.3f, yaw=%.2f°)",
                idx_ + 1, path_.size(),
                goal.pose.pose.position.x, goal.pose.pose.position.y,
                *current_goal_yaw_ * 180.0 / M_PI);
    client_->async_send_goal(goal, opts);
  }
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<NavToPoseSequencer>());
  rclcpp::shutdown();
  return 0;
}

