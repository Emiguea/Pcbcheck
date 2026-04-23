import numpy as np
import cv2
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
import warnings


@dataclass
class RegistrationResult:
    success: bool
    aligned_image: Optional[np.ndarray] = None
    homography: Optional[np.ndarray] = None
    inlier_count: int = 0
    confidence: float = 0.0
    transformation_type: str = 'homography'
    error_message: str = ''


class ImageRegistrator:
    def __init__(
        self,
        feature_detector: str = 'ORB',
        max_features: int = 5000,
        match_threshold: float = 0.75,
        ransac_threshold: float = 5.0,
        min_match_count: int = 10
    ):
        self.feature_detector_name = feature_detector
        self.max_features = max_features
        self.match_threshold = match_threshold
        self.ransac_threshold = ransac_threshold
        self.min_match_count = min_match_count
        
        self.detector = self._create_detector()
        self.matcher = self._create_matcher()
        
        self.template_keypoints = None
        self.template_descriptors = None
        self.template_image = None
    
    def _create_detector(self):
        detector_name = self.feature_detector_name.upper()
        
        if detector_name == 'ORB':
            return cv2.ORB_create(
                nfeatures=self.max_features,
                scaleFactor=1.2,
                nlevels=8,
                edgeThreshold=31,
                firstLevel=0,
                WTA_K=2,
                scoreType=cv2.ORB_HARRIS_SCORE,
                patchSize=31,
                fastThreshold=20
            )
        elif detector_name == 'SIFT':
            try:
                return cv2.SIFT_create(nfeatures=self.max_features)
            except AttributeError:
                warnings.warn("SIFT not available, using ORB instead")
                return cv2.ORB_create(nfeatures=self.max_features)
        elif detector_name == 'AKAZE':
            return cv2.AKAZE_create()
        elif detector_name == 'BRISK':
            return cv2.BRISK_create()
        else:
            warnings.warn(f"Unknown detector {detector_name}, using ORB")
            return cv2.ORB_create(nfeatures=self.max_features)
    
    def _create_matcher(self):
        if self.feature_detector_name.upper() in ['ORB', 'AKAZE', 'BRISK']:
            return cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            return cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    
    def set_template(self, template_image: np.ndarray):
        if len(template_image.shape) == 3:
            gray = cv2.cvtColor(template_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = template_image.copy()
        
        self.template_keypoints, self.template_descriptors = self.detector.detectAndCompute(gray, None)
        self.template_image = template_image.copy()
        
        return {
            'keypoint_count': len(self.template_keypoints) if self.template_keypoints else 0,
            'has_descriptors': self.template_descriptors is not None
        }
    
    def detect_features(self, image: np.ndarray):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        return keypoints, descriptors
    
    def match_features(
        self,
        des1: np.ndarray,
        des2: np.ndarray
    ) -> Tuple[List, List]:
        if des1 is None or des2 is None:
            return [], []
        
        if len(des1) < 2 or len(des2) < 2:
            return [], []
        
        try:
            matches = self.matcher.knnMatch(des1, des2, k=2)
        except Exception as e:
            warnings.warn(f"Feature matching failed: {e}")
            return [], []
        
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.match_threshold * n.distance:
                    good_matches.append(m)
        
        return matches, good_matches
    
    def estimate_homography(
        self,
        kp1: List,
        kp2: List,
        good_matches: List
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if len(good_matches) < self.min_match_count:
            return None, None
        
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        try:
            H, mask = cv2.findHomography(
                src_pts,
                dst_pts,
                cv2.RANSAC,
                self.ransac_threshold
            )
            return H, mask
        except Exception as e:
            warnings.warn(f"Homography estimation failed: {e}")
            return None, None
    
    def estimate_affine(
        self,
        kp1: List,
        kp2: List,
        good_matches: List
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if len(good_matches) < 3:
            return None, None
        
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 2)
        
        try:
            M, mask = cv2.estimateAffine2D(
                src_pts,
                dst_pts,
                method=cv2.RANSAC,
                ransacReprojThreshold=self.ransac_threshold
            )
            return M, mask
        except Exception as e:
            warnings.warn(f"Affine estimation failed: {e}")
            return None, None
    
    def align_image(
        self,
        image: np.ndarray,
        template_image: Optional[np.ndarray] = None,
        method: str = 'homography'
    ) -> RegistrationResult:
        if template_image is not None:
            self.set_template(template_image)
        
        if self.template_keypoints is None or self.template_descriptors is None:
            return RegistrationResult(
                success=False,
                error_message='Template not set or no features found in template'
            )
        
        if self.template_image is None:
            return RegistrationResult(
                success=False,
                error_message='Template image not available'
            )
        
        image_kp, image_des = self.detect_features(image)
        
        if image_kp is None or image_des is None:
            return RegistrationResult(
                success=False,
                error_message='No features found in input image'
            )
        
        _, good_matches = self.match_features(self.template_descriptors, image_des)
        
        if len(good_matches) < self.min_match_count:
            return RegistrationResult(
                success=False,
                error_message=f'Not enough good matches: {len(good_matches)} < {self.min_match_count}'
            )
        
        if method == 'homography':
            H, mask = self.estimate_homography(
                self.template_keypoints,
                image_kp,
                good_matches
            )
            transform_type = 'homography'
        elif method == 'affine':
            H, mask = self.estimate_affine(
                self.template_keypoints,
                image_kp,
                good_matches
            )
            transform_type = 'affine'
        else:
            return RegistrationResult(
                success=False,
                error_message=f'Unknown transformation method: {method}'
            )
        
        if H is None:
            return RegistrationResult(
                success=False,
                error_message='Transformation estimation failed'
            )
        
        inlier_count = int(mask.sum()) if mask is not None else 0
        confidence = inlier_count / max(len(good_matches), 1)
        
        h, w = self.template_image.shape[:2]
        
        try:
            if method == 'homography':
                aligned = cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            else:
                aligned = cv2.warpAffine(image, H, (w, h), flags=cv2.INTER_LINEAR)
        except Exception as e:
            return RegistrationResult(
                success=False,
                error_message=f'Image warping failed: {e}'
            )
        
        return RegistrationResult(
            success=True,
            aligned_image=aligned,
            homography=H,
            inlier_count=inlier_count,
            confidence=confidence,
            transformation_type=transform_type
        )
    
    def draw_matches(
        self,
        image1: np.ndarray,
        image2: np.ndarray,
        kp1: List,
        kp2: List,
        good_matches: List,
        max_draw: int = 50
    ) -> np.ndarray:
        draw_matches = good_matches[:max_draw] if len(good_matches) > max_draw else good_matches
        
        result = cv2.drawMatches(
            image1, kp1,
            image2, kp2,
            draw_matches,
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        
        return result


def simple_align_by_resize(
    image: np.ndarray,
    target_size: Tuple[int, int]
) -> np.ndarray:
    h, w = target_size[:2]
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def align_by_template(
    image: np.ndarray,
    template: np.ndarray,
    method: str = 'feature',
    max_features: int = 5000
) -> Tuple[np.ndarray, float]:
    if method == 'resize':
        h, w = template.shape[:2]
        aligned = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        return aligned, 1.0
    
    registrator = ImageRegistrator(max_features=max_features)
    result = registrator.align_image(image, template, method='homography')
    
    if result.success:
        return result.aligned_image, result.confidence
    else:
        h, w = template.shape[:2]
        aligned = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        return aligned, 0.0
