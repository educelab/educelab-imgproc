import logging
import sys
from importlib.util import find_spec


def has_pyside() -> bool:
    return find_spec("PySide6") is not None


def set_app_info():
    """Name the application, which also gives QSettings its own ImgProc
    preferences file rather than Qt's shared default."""
    from PySide6.QtCore import QCoreApplication

    QCoreApplication.setOrganizationName("EduceLab")
    QCoreApplication.setApplicationName("ImgProc")
    QCoreApplication.setApplicationVersion("1.0.0")


def main():
    if not has_pyside():
        print(
            "PySide6 is not installed. Cannot launch ImgProc editor.", file=sys.stderr
        )
        sys.exit(1)

    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    from educelab.imgproc.editor.main_window import MainWindow
    from educelab.imgproc.editor.util import setup_logging

    app = QApplication(sys.argv)
    set_app_info()

    setup_logging(log_level=logging.DEBUG)
    logger = logging.getLogger("ImgProc")
    logger.info(
        f"Launching {QCoreApplication.organizationName()} "
        f"{QCoreApplication.applicationName()} "
        f"v{QCoreApplication.applicationVersion()}"
    )

    # app_icon = QIcon(app_icon_path())
    # app.setWindowIcon(app_icon)

    main_window = MainWindow()
    main_window.setWindowTitle("ImgProc")
    # main_window.setWindowIcon(app_icon)
    main_window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
