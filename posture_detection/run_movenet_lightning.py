import time
import cv2
import numpy as np
from pygame import mixer
import threading
from ml.movenet import Movenet  # Ensure this is correct
import utils  # Must include visualize()
from gemini_api import analyze_image_with_gemini
import yagmail

yag = yagmail.SMTP(user="harshadsheelwant2@gmail.com", password="rvxrffwrbuzumzjf") # Use an app password if using Gmail
receiver_email = "harshadsheelwant2@gmail.com"

mixer.init()
sit_straight_sound = mixer.Sound('sit_straight.mp3')
too_close_sound = mixer.Sound('too_close.mp3')
sound_enabled = True

# Constants
FRAME_WIDTH = 320
FRAME_HEIGHT = 240
HEAD_FORWARD_THRESHOLD = 20
KEYPOINT_SCORE_THRESHOLD = 0.2

last_bad_posture_time = None
last_too_close_time = None
last_email_time = 0

keypoint_history = {}

def smooth_point(name, current, alpha=0.7):
    if name in keypoint_history:
        prev = keypoint_history[name]
        smoothed = {
            'x': alpha * prev['x'] + (1 - alpha) * current['x'],
            'y': alpha * prev['y'] + (1 - alpha) * current['y']
        }
    else:
        smoothed = {'x': current['x'], 'y': current['y']}
    keypoint_history[name] = smoothed
    return smoothed

def check_posture(kp_dict, frame=None):
    required = ['LEFT_SHOULDER', 'RIGHT_SHOULDER', 'NOSE', 'LEFT_EYE', 'RIGHT_EYE']
    if not all(k in kp_dict and kp_dict[k].score > KEYPOINT_SCORE_THRESHOLD for k in required):
        if frame is not None:
            cv2.putText(frame, "Bad Posture + Too Close", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return {"is_slouching": True, "is_too_close": True}

    # Smooth and calculate
    ls = smooth_point('LEFT_SHOULDER', {'x': kp_dict['LEFT_SHOULDER'].coordinate.x, 'y': kp_dict['LEFT_SHOULDER'].coordinate.y})
    rs = smooth_point('RIGHT_SHOULDER', {'x': kp_dict['RIGHT_SHOULDER'].coordinate.x, 'y': kp_dict['RIGHT_SHOULDER'].coordinate.y})
    nose = smooth_point('NOSE', {'x': kp_dict['NOSE'].coordinate.x, 'y': kp_dict['NOSE'].coordinate.y})
    le = smooth_point('LEFT_EYE', {'x': kp_dict['LEFT_EYE'].coordinate.x, 'y': kp_dict['LEFT_EYE'].coordinate.y})
    re = smooth_point('RIGHT_EYE', {'x': kp_dict['RIGHT_EYE'].coordinate.x, 'y': kp_dict['RIGHT_EYE'].coordinate.y})

    shoulder_cx = (ls['x'] + rs['x']) / 2
    slouching = abs(nose['x'] - shoulder_cx) > HEAD_FORWARD_THRESHOLD

    eye_dist = np.linalg.norm([le['x'] - re['x'], le['y'] - re['y']])
    shoulder_width = np.linalg.norm([ls['x'] - rs['x'], ls['y'] - rs['y']])
    too_close = eye_dist / (shoulder_width + 1e-5) > 0.6

    if frame is not None:
        cv2.line(frame, (int(ls['x']), int(ls['y'])), (int(rs['x']), int(rs['y'])), (255, 255, 0), 2)
        cv2.line(frame, (int(shoulder_cx), int((ls['y'] + rs['y']) / 2)), (int(nose['x']), int(nose['y'])), (0, 255, 255), 2)

    return {"is_slouching": slouching, "is_too_close": too_close}

def play_sound(sound):
    if sound_enabled:
        sound.play()

def send_email_alert(image_path):
    subject = "Posture Alert: Slouching or Too Close"
    prompt = "Write a formal short email describing the posture issue seen in this image. The recipient's name is 'Harshad Sheelwant' and the person sending the email is the HR so consider these things. Keep the text formal and try suggesting the employee a short break if they need it or ask whether they would like to speak to the hr regarding upgrading their desk setup. Don't include 'Subject:' in the mail."
    
    try:
        # Get Gemini Vision's analysis
        ai_description = analyze_image_with_gemini(image_path, prompt)
        
        # Compose and send email
        body = f"The system detected bad posture or a too-close position. \n\n{ai_description}"
        yag.send(to=receiver_email, subject=subject, contents=body, attachments=image_path)
        print("Email with Gemini analysis sent.")
    except Exception as e:
        print(f"Email send failed: {e}")


def send_email_in_background(image_path):
    threading.Thread(target=send_email_alert, args=(image_path,)).start()

def run_posture_feedback():
    global last_bad_posture_time, last_too_close_time, last_email_time

    pose_detector = Movenet('movenet_lightning')
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        person = pose_detector.detect(frame)

        if not person or not person.keypoints:
            cv2.putText(frame, "No person detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Posture Feedback", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            continue

        kp_dict = {kp.body_part.name: kp for kp in person.keypoints}
        frame = utils.visualize(frame, [person])
        posture = check_posture(kp_dict, frame)

        # Text feedback
        cv2.putText(frame, "Good Posture" if not posture["is_slouching"] else "Bad Posture",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if not posture["is_slouching"] else (0, 0, 255), 2)

        cv2.putText(frame, "Safe Distance" if not posture["is_too_close"] else "Too Close!",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if not posture["is_too_close"] else (0, 0, 255), 2)

        now = time.time()

        if posture["is_slouching"]:
            if not last_bad_posture_time or now - last_bad_posture_time > 10:
                play_sound(sit_straight_sound)
                last_bad_posture_time = now
                last_too_close_time = now
                if now - last_email_time > 30:
                    image_path = "bad_posture.jpg"
                    cv2.imwrite(image_path, frame)
                    send_email_in_background(image_path)
                    last_email_time = now
        elif posture["is_too_close"]:
            if not last_too_close_time or now - last_too_close_time > 10:
                play_sound(too_close_sound)
                last_too_close_time = now
                if now - last_email_time > 30:
                    image_path = "too_close.jpg"
                    cv2.imwrite(image_path, frame)
                    send_email_in_background(image_path)
                    last_email_time = now

        if not posture["is_slouching"]:
            last_bad_posture_time = None
        if not posture["is_too_close"]:
            last_too_close_time = None

        cv2.imshow("Posture Feedback", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    run_posture_feedback()