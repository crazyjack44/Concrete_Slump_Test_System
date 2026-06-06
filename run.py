"""混凝土坍落度预测系统 - 启动入口"""

from app import create_app
from config import HOST, PORT, DEBUG

app = create_app()

if __name__ == '__main__':
    print("=" * 50)
    print("  混凝土坍落度预测系统")
    print("  Concrete Slump Prediction System")
    print(f"  访问地址: http://{HOST}:{PORT}")
    print("=" * 50)
    app.run(host=HOST, port=PORT, debug=DEBUG)
