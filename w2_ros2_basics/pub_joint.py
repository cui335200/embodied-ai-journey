import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64


class JointPublisher(Node):
    def __init__(self):
        super().__init__("joint_publisher")
        self.pub = self.create_publisher(Float64, "/joint1_cmd", 10)
        self.timer = self.create_timer(0.1, self.tick)
        self.angle = 0.0

    def tick(self):
        msg = Float64()
        msg.data = self.angle
        self.pub.publish(msg)
        self.get_logger().info(f"publish angle = {msg.data:.2f}")
        self.angle += 0.02


def main():
    rclpy.init()
    node = JointPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()