"""Flask应用工厂"""

from flask import Flask
from config import BASE_DIR
import os


def create_app():
    app = Flask(
        __name__,
        template_folder=os.path.join(BASE_DIR, 'app', 'templates'),
        static_folder=os.path.join(BASE_DIR, 'app', 'static')
    )
    app.config['JSON_AS_ASCII'] = False

    from app.api.camera import camera_bp
    from app.api.predict import predict_bp
    from app.api.train import train_bp
    from app.api.main import main_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(camera_bp, url_prefix='/api/camera')
    app.register_blueprint(predict_bp, url_prefix='/api/predict')
    app.register_blueprint(train_bp, url_prefix='/api/train')

    return app
