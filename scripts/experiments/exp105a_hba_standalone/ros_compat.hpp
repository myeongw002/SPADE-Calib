#ifndef ROS_COMPAT_HPP
#define ROS_COMPAT_HPP

#include <chrono>

namespace ros {
struct Time {
  double s;
  static Time now() {
    using clk = std::chrono::steady_clock;
    return Time{std::chrono::duration<double>(clk::now().time_since_epoch()).count()};
  }
  double toSec() const { return s; }
};
}  // namespace ros

#endif  // ROS_COMPAT_HPP
