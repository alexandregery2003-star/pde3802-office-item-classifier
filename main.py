from ultralytics import YOLO

if __name__ == '__main__':      # needed on Windows, or training can crash on startup
    model = YOLO('yolov8n.pt')
    model.train(data='config.yaml', epochs=50, imgsz=640, device=0, name='detect_50ep')