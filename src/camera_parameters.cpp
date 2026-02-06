#include "image_undistort/camera_parameters.h"
#include "image_undistort/undistorter.h"
#include <sstream>
#include <limits>
#include <cmath>

namespace image_undistort {

namespace {
template <typename Derived>
std::string matrixToString(const Eigen::MatrixBase<Derived>& mat) {
  std::ostringstream oss;
  oss << "[";
  for (int r = 0; r < mat.rows(); ++r) {
    if (r > 0) {
      oss << " ; ";
    }
    oss << "[";
    for (int c = 0; c < mat.cols(); ++c) {
      if (c > 0) {
        oss << ", ";
      }
      oss << mat(r, c);
    }
    oss << "]";
  }
  oss << "]";
  return oss.str();
}

std::string vectorToString(const std::vector<double>& values) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << values[i];
  }
  oss << "]";
  return oss.str();
}

Eigen::Matrix3d projectToSO3(const Eigen::Matrix3d& R_in) {
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      R_in, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
  if (R.determinant() < 0.0) {
    Eigen::Matrix3d U = svd.matrixU();
    U.col(2) *= -1.0;
    R = U * svd.matrixV().transpose();
  }
  return R;
}

Eigen::Matrix4d rigidInverse(const Eigen::Matrix4d& T_in) {
  const Eigen::Matrix3d R = projectToSO3(T_in.topLeftCorner<3, 3>());
  const Eigen::Vector3d t = T_in.topRightCorner<3, 1>();
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.topLeftCorner<3, 3>() = R.transpose();
  T.topRightCorner<3, 1>() = -R.transpose() * t;
  return T;
}
}  // namespace

BaseCameraParameters::BaseCameraParameters(const ros::NodeHandle& nh,
                                           const std::string& camera_namespace,
                                           const bool invert_T) {
  XmlRpc::XmlRpcValue K_in;
  bool K_loaded = false;
  if (nh.getParam(camera_namespace + "/K", K_in)) {
    xmlRpcToMatrix(K_in, &K_);
    K_loaded = true;
  }

  std::vector<double> intrinsics_in;
  if (nh.getParam(camera_namespace + "/intrinsics", intrinsics_in)) {
    if (K_loaded) {
      ROS_WARN(
          "Both K and intrinsics vector given, ignoring intrinsics "
          "vector");
    } else if (intrinsics_in.size() < 4) {
      throw std::runtime_error(
          "Intrinsics vector must have at least 4 values (Fx,Fy,Cx,Cy)");
    }

    K_ = Eigen::Matrix3d::Identity();
    K_(0, 0) = intrinsics_in[intrinsics_in.size() - 4];
    K_(1, 1) = intrinsics_in[intrinsics_in.size() - 3];
    K_(0, 2) = intrinsics_in[intrinsics_in.size() - 2];
    K_(1, 2) = intrinsics_in[intrinsics_in.size() - 1];
  } else if (!K_loaded) {
    throw std::runtime_error("Could not find K or camera intrinsics vector");
  }

  std::vector<double> resolution_in;
  if (nh.getParam(camera_namespace + "/resolution", resolution_in)) {
    if (resolution_in.size() != 2) {
      throw std::runtime_error("Resolution must have exactly 2 values (x,y)");
    }
    resolution_.width = resolution_in[0];
    resolution_.height = resolution_in[1];
  } else {
    throw std::runtime_error("Could not find camera resolution");
  }
  ROS_INFO_STREAM("[InputCam] " << camera_namespace << " resolution="
                  << resolution_.width << "x" << resolution_.height
                  << " K=[" << K_(0, 0) << "," << K_(1, 1) << ","
                  << K_(0, 2) << "," << K_(1, 2) << "]");

  XmlRpc::XmlRpcValue T_in;
  bool T_loaded = false;
  if (nh.getParam(camera_namespace + "/T_cam_imu", T_in)) {
    Eigen::Matrix4d raw_T_cam_imu;
    xmlRpcToMatrix(T_in, &raw_T_cam_imu);
    T_ = rigidInverse(raw_T_cam_imu);
    T_loaded = true;
  } else if (nh.getParam(camera_namespace + "/T_imu_cam", T_in)) {
    Eigen::Matrix4d raw_T_imu_cam;
    xmlRpcToMatrix(T_in, &raw_T_imu_cam);
    T_ = raw_T_imu_cam;
    T_.topLeftCorner<3, 3>() = projectToSO3(T_.topLeftCorner<3, 3>());
    T_loaded = true;
  } else if (nh.getParam(camera_namespace + "/T_cn_cnm1", T_in) ||
             nh.getParam(camera_namespace + "/T", T_in)) {
    xmlRpcToMatrix(T_in, &T_);
    T_loaded = true;
    ROS_WARN_STREAM("Camera " << camera_namespace
                    << " loaded transform from T_cn_cnm1/T; this is a relative"
                       " chain transform and may be invalid unless pre-composed"
                       " to a common frame.");
  } else {
    T_ = Eigen::Matrix4d::Identity();
    ROS_WARN_STREAM("Camera " << camera_namespace
                    << " has no transform, using identity");
  }

  if (invert_T) {
    T_ = rigidInverse(T_);
  }

  XmlRpc::XmlRpcValue P_in;
  if (nh.getParam(camera_namespace + "/P", P_in)) {
    xmlRpcToMatrix(P_in, &P_);

    if (!T_loaded) {
      T_.topLeftCorner<3, 3>() = K_.inverse() * P_.topLeftCorner<3, 3>();
      T_.topRightCorner<3, 1>() = K_.inverse() * P_.topRightCorner<3, 1>();
      T_(3, 3) = 1;
    } else if (!P_.isApprox((Eigen::Matrix<double, 3, 4>() << K_,
                             Eigen::Vector3d::Constant(0))
                                .finished() *
                            T_)) {
      ROS_WARN_ONCE(
          "For given K, T and P ([K,[0;0;0]]*T != P), replacing K with "
          "corrected value");
      K_ = P_.topLeftCorner<3, 3>() * T_.topLeftCorner<3, 3>().inverse();
    }
  } else {
    P_ = (Eigen::Matrix<double, 3, 4>() << K_, Eigen::Vector3d::Constant(0))
             .finished() *
         T_;
  }
}

BaseCameraParameters::BaseCameraParameters(
    const sensor_msgs::CameraInfo& camera_info) {
  resolution_.height = camera_info.height;
  resolution_.width = camera_info.width;

  K_ = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
      camera_info.K.data());

  T_ = Eigen::Matrix4d::Identity();
  T_.topLeftCorner<3, 3>() =
      Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
          camera_info.R.data());

  P_ = Eigen::Map<const Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>(
      camera_info.P.data());

  T_.topRightCorner<3, 1>() = K_.inverse() * P_.topRightCorner<3, 1>();

  if (!P_.topLeftCorner<3, 3>().isApprox(K_ * T_.topLeftCorner<3, 3>())) {
    ROS_WARN_ONCE(
        "For given K, T and P ([K,[0;0;0]]*T != P), replacing K with corrected "
        "value");
    K_ = P_.topLeftCorner<3, 3>() * T_.topLeftCorner<3, 3>().inverse();
  }
}

BaseCameraParameters::BaseCameraParameters(
    const cv::Size& resolution_in, const Eigen::Matrix<double, 4, 4>& T_in,
    const Eigen::Matrix<double, 3, 3>& K_in)
    : resolution_(resolution_in),
      T_(T_in),
      P_((Eigen::Matrix<double, 3, 4>() << K_in, Eigen::Vector3d::Constant(0))
             .finished() *
         T_in),
      K_(K_in) {}

const cv::Size& BaseCameraParameters::resolution() const { return resolution_; }

const Eigen::Matrix<double, 4, 4>& BaseCameraParameters::T() const {
  return T_;
}
const Eigen::Ref<const Eigen::Matrix<double, 3, 3>> BaseCameraParameters::R()
    const {
  return T_.topLeftCorner<3, 3>();
}
const Eigen::Ref<const Eigen::Matrix<double, 3, 1>> BaseCameraParameters::p()
    const {
  return T_.topRightCorner<3, 1>();
}

const Eigen::Matrix<double, 3, 4>& BaseCameraParameters::P() const {
  return P_;
}
const Eigen::Matrix<double, 3, 3>& BaseCameraParameters::K() const {
  return K_;
}

bool BaseCameraParameters::operator==(const BaseCameraParameters& B) const {
  return (resolution() == B.resolution()) && (T() == B.T()) && (P() == B.P()) &&
         (K() == B.K());
}

bool BaseCameraParameters::operator!=(const BaseCameraParameters& B) const {
  return !(*this == B);
}

InputCameraParameters::InputCameraParameters(
    const ros::NodeHandle& nh, const std::string& camera_namespace,
    const bool invert_T)
    : BaseCameraParameters(nh, camera_namespace, invert_T) {
  std::string distortion_model_in, camera_model_in;
  if (!nh.getParam(camera_namespace + "/distortion_model",
                   distortion_model_in) ||
      !nh.getParam(camera_namespace + "/camera_model", camera_model_in)) {
    ROS_WARN(
        "No camera and/or distortion model given, assuming pinhole-radtan");
    distortion_model_ = DistortionModel::RADTAN;
  } else {
    distortion_model_ =
        stringToDistortion(distortion_model_in, camera_model_in);
  }

  std::vector<double> intrinsics_in;
  if (nh.getParam(camera_namespace + "/intrinsics", intrinsics_in)) {
    if (intrinsics_in.size() > 4) {
      D_.push_back(intrinsics_in[0]);
    }
    if (intrinsics_in.size() > 5) {
      D_.push_back(intrinsics_in[1]);
    }
    if (intrinsics_in.size() > 6) {
      throw std::runtime_error(
          "Intrinsics vector cannot have more than 6 values");
    }
  }

  std::vector<double> D_in;
  if (nh.getParam(camera_namespace + "/distortion_coeffs", D_in)) {
    D_.insert(D_.end(), D_in.begin(), D_in.end());
  }

  if (D_.empty()) {
    ROS_WARN(
        "No distortion coefficients found, assuming images are "
        "undistorted");
  }

  // ensure D always has at least 7 elements
  while (D_.size() < 7) {
    D_.push_back(0);
  }
}

InputCameraParameters::InputCameraParameters(
    const sensor_msgs::CameraInfo& camera_info)
    : BaseCameraParameters(camera_info),
      D_(camera_info.D),
      distortion_model_(
          stringToDistortion(camera_info.distortion_model, "pinhole")) {
  // ensure D always has at least 5 elements
  while (D_.size() < 5) {
    D_.push_back(0);
  }
}

InputCameraParameters::InputCameraParameters(
    const cv::Size& resolution_in, const Eigen::Matrix<double, 4, 4>& T_in,
    const Eigen::Matrix<double, 3, 3>& K_in, const std::vector<double>& D_in,
    const DistortionModel& distortion_model)
    : BaseCameraParameters(resolution_in, T_in, K_in),
      D_(D_in),
      distortion_model_(distortion_model) {
  // ensure D always has at least 5 elements
  while (D_.size() < 5) {
    D_.push_back(0);
  }
}

const std::vector<double>& InputCameraParameters::D() const { return D_; }

const DistortionModel& InputCameraParameters::distortionModel() const {
  return distortion_model_;
}

const DistortionModel InputCameraParameters::stringToDistortion(
    const std::string& distortion_model, const std::string& camera_model) {
  std::string lower_case_distortion_model = distortion_model;
  std::string lower_case_camera_model = camera_model;

  std::transform(lower_case_distortion_model.begin(),
                 lower_case_distortion_model.end(),
                 lower_case_distortion_model.begin(), ::tolower);
  std::transform(lower_case_camera_model.begin(), lower_case_camera_model.end(),
                 lower_case_camera_model.begin(), ::tolower);

  if (lower_case_camera_model == "pinhole") {
    if (lower_case_camera_model == std::string("none")) {
      return DistortionModel::NONE;
    } else if ((lower_case_distortion_model == std::string("plumb bob")) ||
               (lower_case_distortion_model == std::string("plumb_bob")) ||
               (lower_case_distortion_model == std::string("radtan"))) {
      return DistortionModel::RADTAN;
    } else if (lower_case_distortion_model == std::string("equidistant")) {
      return DistortionModel::EQUIDISTANT;
    } else if (lower_case_distortion_model == std::string("fov")) {
      return DistortionModel::FOV;
    } else {
      throw std::runtime_error(
          "Unrecognized distortion model for pinhole camera. Valid pinhole "
          "distortion model options are 'none', 'radtan', 'Plumb Bob', "
          "'plumb_bob', "
          "'equidistant' and 'fov'.");
    }

  } else if (lower_case_camera_model == "omni") {
    if ((lower_case_distortion_model == std::string("plumb bob")) ||
        (lower_case_distortion_model == std::string("plumb_bob")) ||
        (lower_case_distortion_model == std::string("radtan"))) {
      return DistortionModel::OMNIRADTAN;
    } else if (lower_case_distortion_model == std::string("none")) {
      return DistortionModel::OMNI;
    } else {
      throw std::runtime_error(
          "Unrecognized distortion model for omni camera. Valid omni "
          "distortion model options are 'none' and 'radtan'.");
    }

  } else if ((lower_case_camera_model == std::string("double_sphere")) ||
             (lower_case_camera_model == std::string("ds"))) {
    return DistortionModel::DOUBLESPHERE;
  } else if (lower_case_camera_model == std::string("unified")) {
    return DistortionModel::UNIFIED;
  } else if ((lower_case_camera_model == std::string("extended_unified")) ||
             (lower_case_camera_model == std::string("eucm"))) {
    return DistortionModel::EXTENDEDUNIFIED;
  } else {
    throw std::runtime_error(
        "Unrecognized camera model. Valid camera models are 'pinhole', "
        "'omni', 'double_sphere', 'ds', 'unified', 'extended_unified' and "
        "'eucm'");
  }
}

bool InputCameraParameters::operator==(const InputCameraParameters& B) const {
  return (*dynamic_cast<const BaseCameraParameters*>(this) == B) &&
         (D() == B.D()) && (distortionModel() == B.distortionModel());
}

bool InputCameraParameters::operator!=(const InputCameraParameters& B) const {
  return !(*this == B);
}

// holds the camera parameters of the input camera and virtual output camera
CameraParametersPair::CameraParametersPair(
    const DistortionProcessing distortion_processing)
    : distortion_processing_(distortion_processing){};

bool CameraParametersPair::setCameraParameters(
    const ros::NodeHandle& nh, const std::string& camera_namespace,
    const CameraIO& io, const bool invert_T) {
  try {
    if (io == CameraIO::INPUT) {
      input_ptr_ = std::make_shared<InputCameraParameters>(nh, camera_namespace,
                                                           invert_T);
    } else {
      output_ptr_ = std::make_shared<OutputCameraParameters>(
          nh, camera_namespace, invert_T);
    }
    return true;
  } catch (std::runtime_error e) {
    ROS_ERROR("%s", e.what());
    return false;
  }
}

bool CameraParametersPair::setCameraParameters(
    const sensor_msgs::CameraInfo& camera_info, const CameraIO& io) {
  try {
    if (io == CameraIO::INPUT) {
      input_ptr_ = std::make_shared<InputCameraParameters>(camera_info);
    } else {
      output_ptr_ = std::make_shared<OutputCameraParameters>(camera_info);
    }
    return true;
  } catch (std::runtime_error e) {
    ROS_ERROR("%s", e.what());
    return false;
  }
}

bool CameraParametersPair::setInputCameraParameters(
    const cv::Size& resolution, const Eigen::Matrix<double, 4, 4>& T,
    const Eigen::Matrix<double, 3, 3>& K, const std::vector<double>& D,
    const DistortionModel& distortion_model) {
  try {
    input_ptr_ = std::make_shared<InputCameraParameters>(resolution, T, K, D,
                                                         distortion_model);
    return true;
  } catch (std::runtime_error e) {
    ROS_ERROR("%s", e.what());
    return false;
  }
}

bool CameraParametersPair::setOutputCameraParameters(
    const cv::Size& resolution, const Eigen::Matrix<double, 4, 4>& T,
    const Eigen::Matrix<double, 3, 3>& K) {
  try {
    output_ptr_ = std::make_shared<OutputCameraParameters>(resolution, T, K);
    return true;
  } catch (std::runtime_error e) {
    ROS_ERROR("%s", e.what());
    return false;
  }
}

bool CameraParametersPair::setOutputFromInput(const double scale) {
  if (!valid(CameraIO::INPUT)) {
    ROS_ERROR(
        "Cannot set output to same values as input, as input is not currently "
        "set");
    return false;
  } else {
    Eigen::Matrix<double, 3, 3> K = input_ptr_->K();
    K(0, 0) *= scale;
    K(1, 1) *= scale;
    setOutputCameraParameters(input_ptr_->resolution(), input_ptr_->T(), K);
    return true;
  }
}

bool CameraParametersPair::setOptimalOutputCameraParameters(
    const double scale, const double output_fx_for_search,
    const double output_fy_for_search, const int output_width_for_search,
    const int output_height_for_search) {
  constexpr bool kVerboseAutoOutSearch = false;
  if (!valid(CameraIO::INPUT)) {
    ROS_ERROR(
        "Optimal output camera parameters cannot be set until the input camera "
        "parameters have been given");
    return false;
  }

  cv::Size resolution_estimate(
      std::ceil(input_ptr_->resolution().width * 0.1),
      std::ceil(input_ptr_->resolution().height * 0.1));
  if (output_width_for_search > 0) {
    resolution_estimate.width = output_width_for_search;
  }
  if (output_height_for_search > 0) {
    resolution_estimate.height = output_height_for_search;
  }
  resolution_estimate.width = std::max(1, resolution_estimate.width);
  resolution_estimate.height = std::max(1, resolution_estimate.height);

  const double fallback_focal_length =
      scale * (input_ptr_->K()(0, 0) + input_ptr_->K()(1, 1)) / 2;
  const bool use_manual_focal_for_search =
      (output_fx_for_search > 0.0 && output_fy_for_search > 0.0);
  const double fx_for_search =
      use_manual_focal_for_search ? output_fx_for_search : fallback_focal_length;
  const double fy_for_search =
      use_manual_focal_for_search ? output_fy_for_search : fallback_focal_length;
  const double focal_for_translation = 0.5 * (fx_for_search + fy_for_search);
  const std::string auto_out_tag = "[AutoOut] ";
  if (kVerboseAutoOutSearch) {
    ROS_INFO_STREAM(auto_out_tag << "========== BEGIN =========="
                    << " scale=" << scale
                    << " input_resolution=" << input_ptr_->resolution().width
                    << "x" << input_ptr_->resolution().height
                    << " focal_length=[" << fx_for_search << ","
                    << fy_for_search << "]"
                    << " distortion_model="
                    << static_cast<int>(input_ptr_->distortionModel()));
    ROS_INFO_STREAM(auto_out_tag << "input_K="
                    << matrixToString(input_ptr_->K()));
    ROS_INFO_STREAM(auto_out_tag << "input_R="
                    << matrixToString(input_ptr_->R()));
    ROS_INFO_STREAM(auto_out_tag << "input_p=["
                    << input_ptr_->p().transpose() << "]");
  }

  Eigen::Matrix<double, 3, 4> P = Eigen::Matrix<double, 3, 4>::Zero();
  P(0, 0) = fx_for_search;
  P(1, 1) = fy_for_search;
  P(2, 2) = 1;
  P(0, 2) = static_cast<double>(resolution_estimate.width) / 2.0;
  P(1, 2) = static_cast<double>(resolution_estimate.height) / 2.0;
  P.topRightCorner<3, 1>() = focal_for_translation * input_ptr_->p();

  std::vector<double> D;
  if (distortion_processing_ == DistortionProcessing::UNDISTORT) {
    D = input_ptr_->D();
  } else {
    D = std::vector<double>(7, 0);
  }
  if (kVerboseAutoOutSearch) {
    ROS_INFO_STREAM(auto_out_tag << "distortion_coeffs="
                    << vectorToString(D));
  }

  const double base_target_half_width =
      static_cast<double>(input_ptr_->resolution().width) / 2.0;
  const double base_target_half_height =
      static_cast<double>(input_ptr_->resolution().height) / 2.0;
  double target_half_width = base_target_half_width;
  double target_half_height = base_target_half_height;

  if ((input_ptr_->distortionModel() == DistortionModel::OMNI ||
       input_ptr_->distortionModel() == DistortionModel::OMNIRADTAN) &&
      !D.empty() && D[0] > 1e-9) {
    const double approx_max_x = input_ptr_->K()(0, 0) / D[0];
    const double approx_max_y = input_ptr_->K()(1, 1) / D[0];
    constexpr double kOmniTargetSafetyMargin = 0.98;
    target_half_width = std::min(target_half_width,
                                 approx_max_x * kOmniTargetSafetyMargin);
    target_half_height = std::min(target_half_height,
                                  approx_max_y * kOmniTargetSafetyMargin);
    if (kVerboseAutoOutSearch) {
      ROS_INFO_STREAM(
          auto_out_tag << "omni bound approx max_offset=["
          << approx_max_x << "," << approx_max_y << "] base_target_half=["
          << base_target_half_width << "," << base_target_half_height
          << "] effective_target_half=[" << target_half_width << ","
          << target_half_height << "]");
    }
  }

  target_half_width = std::max(1.0, target_half_width);
  target_half_height = std::max(1.0, target_half_height);

  constexpr double kAutoResolutionCapMultiplier = 3.0;
  const int max_output_width =
      std::max(1, static_cast<int>(std::ceil(
                      std::max(1.0, scale) *
                      static_cast<double>(input_ptr_->resolution().width) *
                      kAutoResolutionCapMultiplier)));
  const int max_output_height =
      std::max(1, static_cast<int>(std::ceil(
                      std::max(1.0, scale) *
                      static_cast<double>(input_ptr_->resolution().height) *
                      kAutoResolutionCapMultiplier)));
  if (output_width_for_search <= 0) {
    resolution_estimate.width =
        std::min(resolution_estimate.width, max_output_width);
  }
  if (output_height_for_search <= 0) {
    resolution_estimate.height =
        std::min(resolution_estimate.height, max_output_height);
  }

  if (kVerboseAutoOutSearch) {
    ROS_INFO_STREAM(auto_out_tag << "auto resolution caps width<="
                    << max_output_width << " height<=" << max_output_height);
  }

  double prev_max_x = -1.0;
  double prev_max_y = -1.0;
  int stable_x_count = 0;
  int stable_y_count = 0;
  const double saturation_rel_tol = 0.005;  // 0.5%
  const int saturation_stable_iters = 5;
  bool width_cap_warned = false;
  bool height_cap_warned = false;

  // Find the resolution of the output image.
  for (size_t i = 0; i < kFocalLengthEstimationAttempts; ++i) {
    double max_x = 0.0;
    double max_y = 0.0;
    double min_distorted_x = std::numeric_limits<double>::infinity();
    double max_distorted_x = -std::numeric_limits<double>::infinity();
    double min_distorted_y = std::numeric_limits<double>::infinity();
    double max_distorted_y = -std::numeric_limits<double>::infinity();
    size_t non_finite_count = 0;
    size_t valid_x_count = 0;
    size_t valid_y_count = 0;

    const int width_est = std::max(1, resolution_estimate.width);
    const int height_est = std::max(1, resolution_estimate.height);

    // X extrema come from left/right boundaries.
    for (int v = 0; v < height_est; ++v) {
      for (int edge = 0; edge < 2; ++edge) {
        const int u = (edge == 0) ? 0 : (width_est - 1);
        if (edge == 1 && width_est == 1) {
          continue;
        }
        Eigen::Vector2d distorted_pixel_location;
        Undistorter::distortPixel(input_ptr_->K(), input_ptr_->R(), P,
                                  input_ptr_->distortionModel(), D,
                                  Eigen::Vector2d(u, v),
                                  &distorted_pixel_location);
        if (!std::isfinite(distorted_pixel_location.x()) ||
            !std::isfinite(distorted_pixel_location.y())) {
          ++non_finite_count;
          continue;
        }
        ++valid_x_count;
        min_distorted_x = std::min(min_distorted_x, distorted_pixel_location.x());
        max_distorted_x = std::max(max_distorted_x, distorted_pixel_location.x());
        min_distorted_y = std::min(min_distorted_y, distorted_pixel_location.y());
        max_distorted_y = std::max(max_distorted_y, distorted_pixel_location.y());
        max_x = std::max(
            max_x, std::abs(base_target_half_width - distorted_pixel_location.x()));
      }
    }

    // Y extrema come from top/bottom boundaries.
    for (int u = 0; u < width_est; ++u) {
      for (int edge = 0; edge < 2; ++edge) {
        const int v = (edge == 0) ? 0 : (height_est - 1);
        if (edge == 1 && height_est == 1) {
          continue;
        }
        Eigen::Vector2d distorted_pixel_location;
        Undistorter::distortPixel(input_ptr_->K(), input_ptr_->R(), P,
                                  input_ptr_->distortionModel(), D,
                                  Eigen::Vector2d(u, v),
                                  &distorted_pixel_location);
        if (!std::isfinite(distorted_pixel_location.x()) ||
            !std::isfinite(distorted_pixel_location.y())) {
          ++non_finite_count;
          continue;
        }
        ++valid_y_count;
        min_distorted_x = std::min(min_distorted_x, distorted_pixel_location.x());
        max_distorted_x = std::max(max_distorted_x, distorted_pixel_location.x());
        min_distorted_y = std::min(min_distorted_y, distorted_pixel_location.y());
        max_distorted_y = std::max(max_distorted_y, distorted_pixel_location.y());
        max_y = std::max(
            max_y, std::abs(base_target_half_height - distorted_pixel_location.y()));
      }
    }

    if (valid_x_count == 0 || valid_y_count == 0) {
      ROS_ERROR_STREAM(
          auto_out_tag << "failed: no finite edge samples"
          << " valid_x_count=" << valid_x_count
          << " valid_y_count=" << valid_y_count
          << " non_finite_count=" << non_finite_count);
      return false;
    }
    if (max_x < 1e-9 || max_y < 1e-9) {
      ROS_ERROR_STREAM(auto_out_tag << "failed: degenerate "
                       << "max_x=" << max_x << " max_y=" << max_y);
      return false;
    }
    if (!std::isfinite(min_distorted_x)) {
      min_distorted_x = 0.0;
      max_distorted_x = 0.0;
      min_distorted_y = 0.0;
      max_distorted_y = 0.0;
    }

    constexpr double kMinScalePerIter = 0.7;
    constexpr double kMaxScalePerIter = 1.4;
    const double raw_width_scale = target_half_width / max_x;
    const double raw_height_scale = target_half_height / max_y;
    const double width_scale =
        std::min(kMaxScalePerIter, std::max(kMinScalePerIter, raw_width_scale));
    const double height_scale = std::min(
        kMaxScalePerIter, std::max(kMinScalePerIter, raw_height_scale));

    cv::Size resolution_update;
    resolution_update.width = std::max(
        1, static_cast<int>(std::floor(
               static_cast<double>(resolution_estimate.width) * width_scale)));
    resolution_update.height = std::max(
        1, static_cast<int>(std::floor(
               static_cast<double>(resolution_estimate.height) * height_scale)));

    if (output_width_for_search > 0) {
      resolution_update.width = output_width_for_search;
    }
    if (output_height_for_search > 0) {
      resolution_update.height = output_height_for_search;
    }

    double rel_change_x = std::numeric_limits<double>::infinity();
    double rel_change_y = std::numeric_limits<double>::infinity();
    if (prev_max_x > 0.0) {
      rel_change_x = std::abs(max_x - prev_max_x) / std::max(1.0, prev_max_x);
      stable_x_count =
          (rel_change_x < saturation_rel_tol) ? (stable_x_count + 1) : 0;
    }
    if (prev_max_y > 0.0) {
      rel_change_y = std::abs(max_y - prev_max_y) / std::max(1.0, prev_max_y);
      stable_y_count =
          (rel_change_y < saturation_rel_tol) ? (stable_y_count + 1) : 0;
    }

    const double target_err_x =
        std::abs(max_x - target_half_width) / std::max(1.0, target_half_width);
    const double target_err_y =
        std::abs(max_y - target_half_height) / std::max(1.0, target_half_height);
    const bool saturated_x =
        (stable_x_count >= saturation_stable_iters) &&
        (target_err_x < saturation_rel_tol || max_x < target_half_width);
    const bool saturated_y =
        (stable_y_count >= saturation_stable_iters) &&
        (target_err_y < saturation_rel_tol || max_y < target_half_height);

    if (saturated_x && resolution_update.width != resolution_estimate.width) {
      if (kVerboseAutoOutSearch) {
        ROS_WARN_STREAM(
            auto_out_tag << "width saturated near max_x="
            << max_x << " (target=" << target_half_width
            << "), freezing width at " << resolution_estimate.width);
      }
      resolution_update.width = resolution_estimate.width;
    }
    if (saturated_y && resolution_update.height != resolution_estimate.height) {
      if (kVerboseAutoOutSearch) {
        ROS_WARN_STREAM(
            auto_out_tag << "height saturated near max_y="
            << max_y << " (target=" << target_half_height
            << "), freezing height at " << resolution_estimate.height);
      }
      resolution_update.height = resolution_estimate.height;
    }

    if (output_width_for_search <= 0 &&
        resolution_update.width > max_output_width) {
      if (!width_cap_warned) {
        if (kVerboseAutoOutSearch) {
          ROS_WARN_STREAM(
              auto_out_tag << "width hit hard cap ("
              << max_output_width << "), clamping automatic estimate");
        }
        width_cap_warned = true;
      }
      resolution_update.width = max_output_width;
    }
    if (output_height_for_search <= 0 &&
        resolution_update.height > max_output_height) {
      if (!height_cap_warned) {
        if (kVerboseAutoOutSearch) {
          ROS_WARN_STREAM(
              auto_out_tag << "height hit hard cap ("
              << max_output_height << "), clamping automatic estimate");
        }
        height_cap_warned = true;
      }
      resolution_update.height = max_output_height;
    }

    const double width_growth =
        static_cast<double>(resolution_update.width) /
        std::max(1, resolution_estimate.width);
    const double height_growth =
        static_cast<double>(resolution_update.height) /
        std::max(1, resolution_estimate.height);

    prev_max_x = max_x;
    prev_max_y = max_y;

    if (kVerboseAutoOutSearch && saturated_x && saturated_y) {
      ROS_INFO_STREAM(
          auto_out_tag << "both dimensions saturated at iter="
          << i << " (max_x=" << max_x << ", target_x=" << target_half_width
          << ", max_y=" << max_y << ", target_y=" << target_half_height
          << "), stopping updates");
    }

    if (resolution_update == resolution_estimate) {
      if (kVerboseAutoOutSearch) {
        ROS_INFO_STREAM(auto_out_tag << "converged at iter=" << i
                        << " resolution=" << resolution_estimate.width << "x"
                        << resolution_estimate.height << " max_x=" << max_x
                        << " max_y=" << max_y << " finite_range_x=["
                        << min_distorted_x << "," << max_distorted_x
                        << "] finite_range_y=[" << min_distorted_y << ","
                        << max_distorted_y << "] non_finite_count="
                        << non_finite_count << " rel_change=["
                        << rel_change_x << "," << rel_change_y
                        << "] stable_count=[" << stable_x_count << ","
                        << stable_y_count << "] target_half=["
                        << target_half_width << "," << target_half_height
                        << "]");
      }
      break;
    } else {
      if (kVerboseAutoOutSearch && (i < 5 || (i % 10) == 0)) {
        ROS_INFO_STREAM(auto_out_tag << "iter=" << i
                        << " resolution " << resolution_estimate.width << "x"
                        << resolution_estimate.height << " -> "
                        << resolution_update.width << "x"
                        << resolution_update.height << " growth=["
                        << width_growth << "," << height_growth
                        << "] max_x=" << max_x << " max_y=" << max_y
                        << " finite_range_x=[" << min_distorted_x << ","
                        << max_distorted_x << "] finite_range_y=["
                        << min_distorted_y << "," << max_distorted_y
                        << "] non_finite_count=" << non_finite_count
                        << " rel_change=[" << rel_change_x << ","
                        << rel_change_y << "] stable_count=["
                        << stable_x_count << "," << stable_y_count
                        << "] raw_scale=[" << raw_width_scale << ","
                        << raw_height_scale << "] target_half=["
                        << target_half_width << "," << target_half_height
                        << "]");
      }
      resolution_estimate = resolution_update;
      P(0, 2) = static_cast<double>(resolution_estimate.width) / 2.0;
      P(1, 2) = static_cast<double>(resolution_estimate.height) / 2.0;
      if (kVerboseAutoOutSearch && i < 3) {
        ROS_INFO_STREAM(auto_out_tag << "iter=" << i
                        << " updated_P=" << matrixToString(P));
      }
    }
  }

  // create final camera parameters
  Eigen::Matrix3d K = P.topLeftCorner<3, 3>();
  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.topRightCorner<3, 1>() = input_ptr_->p();

  const bool ok = setOutputCameraParameters(resolution_estimate, T, K);
  if (kVerboseAutoOutSearch) {
    ROS_INFO_STREAM(auto_out_tag << "resolution=" << resolution_estimate.width
                    << "x" << resolution_estimate.height << " K=["
                    << K(0, 0) << "," << K(1, 1) << "," << K(0, 2) << ","
                    << K(1, 2) << "]");
  }
  return ok;
}

void CameraParametersPair::generateCameraInfoMessage(
    const CameraIO& io, sensor_msgs::CameraInfo* camera_info) const {
  if (!valid()) {
    throw std::runtime_error(
        "Attempted to get output camera_info before a valid input and output "
        "has been set");
  } else {
    std::shared_ptr<BaseCameraParameters> camera_parameters_ptr;
    if (io == CameraIO::INPUT) {
      camera_parameters_ptr = input_ptr_;
    } else {
      camera_parameters_ptr = output_ptr_;
    }

    camera_info->height = camera_parameters_ptr->resolution().height;
    camera_info->width = camera_parameters_ptr->resolution().width;

    Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
        camera_info->K.data()) = camera_parameters_ptr->K();

    Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(
        camera_info->R.data()) = camera_parameters_ptr->R();

    Eigen::Map<Eigen::Matrix<double, 3, 4, Eigen::RowMajor>>(
        camera_info->P.data()) = camera_parameters_ptr->P();

    if (io == CameraIO::OUTPUT ||
        distortion_processing_ == DistortionProcessing::UNDISTORT) {
      camera_info->D = std::vector<double>(5, 0);
    } else {
      camera_info->D = input_ptr_->D();
    }
    if (input_ptr_->distortionModel() == DistortionModel::RADTAN) {
      camera_info->distortion_model = "radtan";
    } else {
      camera_info->distortion_model = "equidistant";
    }
  }
}

const DistortionProcessing& CameraParametersPair::distortionProcessing() const {
  return distortion_processing_;
}

const std::shared_ptr<InputCameraParameters>&
CameraParametersPair::getInputPtr() const {
  return input_ptr_;
}
const std::shared_ptr<OutputCameraParameters>&
CameraParametersPair::getOutputPtr() const {
  return output_ptr_;
}

bool CameraParametersPair::valid() const {
  return (input_ptr_ != nullptr) && (output_ptr_ != nullptr);
}

bool CameraParametersPair::valid(const CameraIO& io) const {
  if (io == CameraIO::INPUT) {
    return input_ptr_ != nullptr;
  } else {
    return output_ptr_ != nullptr;
  }
}

bool CameraParametersPair::operator==(const CameraParametersPair& B) const {
  return *getInputPtr() == *B.getInputPtr() &&
         (*getOutputPtr() == *B.getOutputPtr());
}

bool CameraParametersPair::operator!=(const CameraParametersPair& B) const {
  return !(*this == B);
}

StereoCameraParameters::StereoCameraParameters(const double scale)
    : scale_(scale),
      has_manual_shared_output_(false),
      manual_output_resolution_(0, 0),
      manual_output_K_(Eigen::Matrix3d::Zero()),
      has_manual_output_focal_(false),
      manual_output_fx_(0.0),
      manual_output_fy_(0.0),
      has_manual_output_resolution_constraints_(false),
      manual_output_width_(0),
      manual_output_height_(0){};

bool StereoCameraParameters::setInputCameraParameters(
    const ros::NodeHandle& nh, const std::string& camera_namespace,
    const CameraSide& side, const bool invert_T) {
  bool success;
  if (side == CameraSide::FIRST) {
    success = first_.setCameraParameters(nh, camera_namespace, CameraIO::INPUT,
                                         invert_T);
  } else {
    success = second_.setCameraParameters(nh, camera_namespace, CameraIO::INPUT,
                                          invert_T);
  }
  if (valid(CameraSide::FIRST, CameraIO::INPUT) &&
      valid(CameraSide::SECOND, CameraIO::INPUT)) {
    generateRectificationParameters();
  }
  return success;
}

bool StereoCameraParameters::setInputCameraParameters(
    const sensor_msgs::CameraInfo& camera_info, const CameraSide& side) {
  try {
    if (side == CameraSide::FIRST) {
      first_.setCameraParameters(camera_info, CameraIO::INPUT);
    } else {
      second_.setCameraParameters(camera_info, CameraIO::INPUT);
    }
    if (valid(CameraSide::FIRST, CameraIO::INPUT) &&
        valid(CameraSide::SECOND, CameraIO::INPUT)) {
      generateRectificationParameters();
    }
    return true;
  } catch (std::runtime_error e) {
    ROS_ERROR("%s", e.what());
    return false;
  }
}

bool StereoCameraParameters::setInputCameraParameters(
    const cv::Size& resolution, const Eigen::Matrix<double, 4, 4>& T,
    const Eigen::Matrix<double, 3, 3>& K, const std::vector<double>& D,
    const DistortionModel& distortion_model, const CameraSide& side) {
  try {
    if (side == CameraSide::FIRST) {
      first_.setInputCameraParameters(resolution, T, K, D, distortion_model);
    } else {
      second_.setInputCameraParameters(resolution, T, K, D, distortion_model);
    }
    if (valid(CameraSide::FIRST, CameraIO::INPUT) &&
        valid(CameraSide::SECOND, CameraIO::INPUT)) {
      generateRectificationParameters();
    }
    return true;
  } catch (std::runtime_error e) {
    ROS_ERROR("%s", e.what());
    return false;
  }
}

void StereoCameraParameters::generateCameraInfoMessage(
    const CameraSide& side, const CameraIO& io,
    sensor_msgs::CameraInfo* camera_info) const {
  if (side == CameraSide::FIRST) {
    first_.generateCameraInfoMessage(io, camera_info);
  } else {
    second_.generateCameraInfoMessage(io, camera_info);
  }
}

bool StereoCameraParameters::setSharedOutputCameraParameters(
    const cv::Size& resolution, const Eigen::Matrix<double, 3, 3>& K) {
  if (!valid(CameraSide::FIRST, CameraIO::OUTPUT) ||
      !valid(CameraSide::SECOND, CameraIO::OUTPUT)) {
    ROS_ERROR(
        "Cannot override stereo output camera parameters before rectification "
        "outputs are available");
    return false;
  }

  const bool ok_first = first_.setOutputCameraParameters(
      resolution, first_.getOutputPtr()->T(), K);
  const bool ok_second = second_.setOutputCameraParameters(
      resolution, second_.getOutputPtr()->T(), K);
  return ok_first && ok_second;
}

void StereoCameraParameters::setManualSharedOutputParameters(
    const cv::Size& resolution, const Eigen::Matrix<double, 3, 3>& K) {
  has_manual_shared_output_ = true;
  manual_output_resolution_ = resolution;
  manual_output_K_ = K;
}

void StereoCameraParameters::clearManualSharedOutputParameters() {
  has_manual_shared_output_ = false;
}

bool StereoCameraParameters::hasManualSharedOutputParameters() const {
  return has_manual_shared_output_;
}

void StereoCameraParameters::setManualOutputFocalLengths(const double fx,
                                                         const double fy) {
  has_manual_output_focal_ = true;
  manual_output_fx_ = fx;
  manual_output_fy_ = fy;
}

void StereoCameraParameters::clearManualOutputFocalLengths() {
  has_manual_output_focal_ = false;
}

bool StereoCameraParameters::hasManualOutputFocalLengths() const {
  return has_manual_output_focal_;
}

void StereoCameraParameters::setManualOutputResolutionConstraints(
    const int width, const int height) {
  has_manual_output_resolution_constraints_ = (width > 0 || height > 0);
  manual_output_width_ = std::max(0, width);
  manual_output_height_ = std::max(0, height);
}

void StereoCameraParameters::clearManualOutputResolutionConstraints() {
  has_manual_output_resolution_constraints_ = false;
  manual_output_width_ = 0;
  manual_output_height_ = 0;
}

bool StereoCameraParameters::hasManualOutputResolutionConstraints() const {
  return has_manual_output_resolution_constraints_;
}

bool StereoCameraParameters::valid() const {
  return first_.valid() && second_.valid();
}
bool StereoCameraParameters::valid(const CameraSide& side,
                                   const CameraIO& io) const {
  if (side == CameraSide::FIRST) {
    return first_.valid(io);
  } else {
    return second_.valid(io);
  }
}

bool StereoCameraParameters::generateRectificationParameters() {
  constexpr bool kVerboseRectifyLogs = false;
  const std::string rectify_tag = "[Rectify] ";
  if (kVerboseRectifyLogs) {
    ROS_INFO_STREAM(rectify_tag << "========== BEGIN ==========");
    ROS_INFO_STREAM(rectify_tag << "first_input_p=["
                    << first_.getInputPtr()->p().transpose()
                    << "] second_input_p=["
                    << second_.getInputPtr()->p().transpose() << "]");
    ROS_INFO_STREAM(rectify_tag << "first_input_R="
                    << matrixToString(first_.getInputPtr()->R()));
    ROS_INFO_STREAM(rectify_tag << "second_input_R="
                    << matrixToString(second_.getInputPtr()->R()));
  }
  if (first_.getInputPtr()->p().isApprox(second_.getInputPtr()->p())) {
    ROS_ERROR(
        "Stereo rectification cannot be performed on cameras with a baseline "
        "of zero");
    return false;
  }

  // Build rectification basis from the ordered stereo pair:
  // x points from first -> second camera, so first stays on the left
  // (negative x) side in the rectified frame.
  Eigen::Vector3d x = second_.getInputPtr()->p() - first_.getInputPtr()->p();
  Eigen::Vector3d y = second_.getInputPtr()->R().col(2).cross(x);
  if (y.norm() < 1e-12) {
    // Fallback for near-degenerate cases where second optical axis is
    // almost parallel to the baseline.
    y = first_.getInputPtr()->R().col(2).cross(x);
  }
  Eigen::Vector3d z = x.cross(y);
  const double x_norm = x.norm();
  const double y_norm = y.norm();
  const double z_norm = z.norm();
  if (x_norm < 1e-12 || y_norm < 1e-12 || z_norm < 1e-12) {
    ROS_ERROR_STREAM(rectify_tag
                     << "degenerate rectification basis: norms x="
                     << x_norm << " y=" << y_norm << " z=" << z_norm);
    return false;
  }

  Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
  T.topLeftCorner<3, 3>() << x.normalized(), y.normalized(), z.normalized();
  if (kVerboseRectifyLogs) {
    ROS_INFO_STREAM(rectify_tag << "basis initial x=[" << x.transpose()
                    << "] y=[" << y.transpose() << "] z=["
                    << z.transpose() << "]");
    ROS_INFO_STREAM(rectify_tag << "basis norms x=" << x_norm
                    << " y=" << y_norm << " z=" << z_norm);
  }
  const Eigen::Matrix3d rect_R = T.topLeftCorner<3, 3>();
  const double rect_det = rect_R.determinant();
  const double rect_orth_err =
      (rect_R.transpose() * rect_R - Eigen::Matrix3d::Identity()).norm();
  if (kVerboseRectifyLogs) {
    ROS_INFO_STREAM(rectify_tag << "matrix initial R="
                    << matrixToString(rect_R));
    ROS_INFO_STREAM(rectify_tag << "matrix det(R)="
                    << rect_det << " orth_err=" << rect_orth_err);
  }

  // Enforce ROS optical-style y-down in world/IMU frame (+Z is up):
  // require y·up < 0. Flip y/z together to keep a right-handed basis.
  const Eigen::Vector3d world_up = Eigen::Vector3d::UnitZ();
  const double y_dot_up_before = T.topLeftCorner<3, 3>().col(1).dot(world_up);
  if (kVerboseRectifyLogs) {
    ROS_INFO_STREAM(rectify_tag << "y-axis dot world_up before constraint="
                    << y_dot_up_before);
  }
  if (y_dot_up_before > 0.0) {
    T.topLeftCorner<3, 3>().col(1) *= -1.0;
    T.topLeftCorner<3, 3>().col(2) *= -1.0;
    if (kVerboseRectifyLogs) {
      ROS_INFO_STREAM(rectify_tag
                      << "applied y-down constraint (flipped y/z)");
      ROS_INFO_STREAM(rectify_tag << "matrix after y-down R="
                      << matrixToString(T.topLeftCorner<3, 3>()));
    }
  }
  const double y_dot_up_after =
      T.topLeftCorner<3, 3>().col(1).dot(world_up);
  if (kVerboseRectifyLogs) {
    ROS_INFO_STREAM(rectify_tag << "y-axis dot world_up after constraint="
                    << y_dot_up_after);
  }

  first_.setInputCameraParameters(
      first_.getInputPtr()->resolution(),
      T.inverse() * first_.getInputPtr()->T(), first_.getInputPtr()->K(),
      first_.getInputPtr()->D(), first_.getInputPtr()->distortionModel());
  second_.setInputCameraParameters(
      second_.getInputPtr()->resolution(),
      T.inverse() * second_.getInputPtr()->T(), second_.getInputPtr()->K(),
      second_.getInputPtr()->D(), second_.getInputPtr()->distortionModel());
  if (kVerboseRectifyLogs) {
    ROS_INFO_STREAM(rectify_tag << "rectified first_p=["
                    << first_.getInputPtr()->p().transpose() << "] second_p=["
                    << second_.getInputPtr()->p().transpose() << "]");
    ROS_INFO_STREAM(
        rectify_tag << "rectified baseline="
                    << (first_.getInputPtr()->p() - second_.getInputPtr()->p())
                           .transpose());
  }

  if (has_manual_shared_output_) {
    if (manual_output_resolution_.width <= 0 ||
        manual_output_resolution_.height <= 0) {
      ROS_ERROR("Manual output override has invalid resolution");
      return false;
    }
    if (!first_.setOutputCameraParameters(manual_output_resolution_,
                                          first_.getInputPtr()->T(),
                                          manual_output_K_) ||
        !second_.setOutputCameraParameters(manual_output_resolution_,
                                           second_.getInputPtr()->T(),
                                           manual_output_K_)) {
      ROS_ERROR("Failed to apply manual stereo output parameters");
      return false;
    }
    return true;
  }

  const double output_fx_for_search =
      has_manual_output_focal_ ? manual_output_fx_ : 0.0;
  const double output_fy_for_search =
      has_manual_output_focal_ ? manual_output_fy_ : 0.0;
  const int output_width_for_search =
      has_manual_output_resolution_constraints_ ? manual_output_width_ : 0;
  const int output_height_for_search =
      has_manual_output_resolution_constraints_ ? manual_output_height_ : 0;

  // set individual outputs
  if (!first_.setOptimalOutputCameraParameters(
          scale_, output_fx_for_search, output_fy_for_search,
          output_width_for_search, output_height_for_search) ||
      !second_.setOptimalOutputCameraParameters(
          scale_, output_fx_for_search, output_fy_for_search,
          output_width_for_search, output_height_for_search)) {
    ROS_ERROR("Automatic generation of stereo output parameters failed");
    return false;
  }

  // grab most conservative values
  cv::Size resolution(std::min(first_.getOutputPtr()->resolution().width,
                               second_.getOutputPtr()->resolution().width),
                      std::min(first_.getOutputPtr()->resolution().height,
                               second_.getOutputPtr()->resolution().height));
  if (kVerboseRectifyLogs) {
    ROS_INFO_STREAM(rectify_tag << "individual outputs first="
                    << first_.getOutputPtr()->resolution().width << "x"
                    << first_.getOutputPtr()->resolution().height
                    << " second="
                    << second_.getOutputPtr()->resolution().width << "x"
                    << second_.getOutputPtr()->resolution().height);
    ROS_INFO_STREAM(rectify_tag << "individual K first="
                    << matrixToString(first_.getOutputPtr()->K())
                    << " second=" << matrixToString(second_.getOutputPtr()->K()));
  }

  Eigen::Matrix3d K = Eigen::Matrix3d::Zero();
  K(0, 0) = std::max(first_.getOutputPtr()->K()(0, 0),
                     second_.getOutputPtr()->K()(0, 0));
  K(1, 1) = std::max(first_.getOutputPtr()->K()(1, 1),
                     second_.getOutputPtr()->K()(1, 1));
  K(0, 2) = static_cast<double>(resolution.width) / 2.0;
  K(1, 2) = static_cast<double>(resolution.height) / 2.0;
  K(2, 2) = 1;

  // set the new consistent outputs
  if (!first_.setOutputCameraParameters(resolution, first_.getOutputPtr()->T(),
                                        K) ||
      !second_.setOutputCameraParameters(resolution,
                                         second_.getOutputPtr()->T(), K)) {
    ROS_ERROR("Automatic generation of stereo output parameters failed");
    return false;
  }
  return true;
}

const CameraParametersPair& StereoCameraParameters::getFirst() const {
  return first_;
}

const CameraParametersPair& StereoCameraParameters::getSecond() const {
  return second_;
}
}  // namespace image_undistort
