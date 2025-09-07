#include <iostream>
#include "rclcpp/rclcpp.hpp"
#include "nav_msgs/msg/path.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_msgs/action/navigate_through_poses.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "json/json.h"
#include <string>
#include <fstream>
#include <unistd.h>  // for getcwd
#include <limits.h>  // for PATH_MAX

using NavigateThroughPoses = nav2_msgs::action::NavigateThroughPoses;
using namespace std::chrono_literals;


class JsonReader{
private:
    Json::Value root;
    std::string errorMsg;
    Json::CharReaderBuilder builder;
public:
    JsonReader(){};

    bool readJSON(const std::string& filename = "world_paths.json"){
        std::ifstream file;
        file.open(filename);

        char cwd[PATH_MAX];
        getcwd(cwd, sizeof(cwd));
        RCLCPP_INFO(rclcpp::get_logger("JsonReader"), "CWD is: %s", cwd);


        // Check if the file was successfully opened
        if (!file.is_open()) {
            RCLCPP_ERROR(rclcpp::get_logger("JsonReader"), "Failed to open file.");
            return false;
        }

        // if (Json::parseFromStream(builder, file, &root, &errorMsg)) {
        //     Json::StreamWriterBuilder writer;
        //     std::string raw_json = Json::writeString(writer, root);
        //     RCLCPP_INFO(rclcpp::get_logger("JsonReader"), "Parsed JSON:\n%s", raw_json.c_str());
        //     return true;
        // }


        if (!Json::parseFromStream(builder, file, &root, &errorMsg)) {
            RCLCPP_ERROR(rclcpp::get_logger("JsonReader"), "Failed to parse JSON: %s", errorMsg.c_str());
            return false;
        }

        return true;

    }

    Json::Value getRoot() const {
        return root;
    }

    std::string getError() const {
        return errorMsg;
    }

    void print() const {
        Json::StreamWriterBuilder writer;
        std::cout << Json::writeString(writer, root) << std::endl;
    }

};


class CustomPathExecutor : public rclcpp::Node {
public:
    CustomPathExecutor(const Json::Value& root) : Node("custom_path_follower") {
        action_client_ = rclcpp_action::create_client<NavigateThroughPoses>(this, "navigate_through_poses");

        //  FIX: initialize publisher inside the constructor
        debug_path_pub_ = this->create_publisher<nav_msgs::msg::Path>("planned_path", 10);

        while (!action_client_->wait_for_action_server(std::chrono::seconds(2))) {
            RCLCPP_INFO(this->get_logger(), "Waiting for navigate_through_poses action server...");
        }

        std::vector<geometry_msgs::msg::PoseStamped> path = convert_json_to_path(root);

        if (path.empty()) {
            RCLCPP_ERROR(this->get_logger(), "No valid path found in JSON.");
            return;
        }

        NavigateThroughPoses::Goal goal_msg;
        goal_msg.behavior_tree = "";
        goal_msg.poses = path;

        //  Publish for RViz visualization
        nav_msgs::msg::Path debug_path;
        debug_path.header.frame_id = "map";
        debug_path.header.stamp = now();
        debug_path.poses = path;
        debug_path_pub_->publish(debug_path);

        RCLCPP_INFO(this->get_logger(), "Published debug path with %zu poses", debug_path.poses.size());

        auto send_goal_options = rclcpp_action::Client<NavigateThroughPoses>::SendGoalOptions();
        send_goal_options.result_callback = [this](const auto & result) {
            RCLCPP_INFO(this->get_logger(), "Navigation finished with status: %d", result.code);
        };

        action_client_->async_send_goal(goal_msg, send_goal_options);
        RCLCPP_INFO(this->get_logger(), "Sent NavigateThroughPoses goal with %zu poses", path.size());
    }

private:
    rclcpp_action::Client<NavigateThroughPoses>::SharedPtr action_client_;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr debug_path_pub_;

    std::vector<geometry_msgs::msg::PoseStamped> convert_json_to_path(const Json::Value& root) {
        std::vector<geometry_msgs::msg::PoseStamped> path;


        
        const Json::Value& region = root[0];

        if (!region.isObject() || !region.isMember("points") || !region["points"].isArray()) {
            RCLCPP_ERROR(this->get_logger(), "Region[0] missing 'points' or is not valid.");
            return path;
        }

        const Json::Value& points = region["points"];


        for (size_t i = 0; i < points.size(); ++i) {
            const auto& point = points[static_cast<int>(i)];
            if (!point.isArray() || point.size() < 2) continue;

            double x = point[0].asDouble();
            double y = point[1].asDouble();

            RCLCPP_INFO(this->get_logger(), "Pose %zu: x=%.3f, y=%.3f", i, x, y);

            geometry_msgs::msg::PoseStamped pose;
            pose.header.frame_id = "map";
            pose.header.stamp = now();
            pose.pose.position.x = x;
            pose.pose.position.y = y;
            pose.pose.orientation.w = 1.0;

            path.push_back(pose);
        }

        return path;
    }
};






int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    JsonReader MyReader;
    MyReader.readJSON();
    auto node = std::make_shared<CustomPathExecutor>(MyReader.getRoot());
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}

