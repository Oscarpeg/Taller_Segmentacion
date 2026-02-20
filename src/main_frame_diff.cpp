#include "frame_diff.h"
#include <iostream>

using namespace cv;
using namespace std;

int main(int argc, char** argv) {
    // ========================================================================
    // Configurar la fuente de video
    // ========================================================================
    // Se puede pasar la ruta del video como argumento o usar la camara (indice 0)
    VideoCapture cap;

    if (argc > 1) {
        // Abrir archivo de video pasado como argumento
        cap.open(argv[1]);
        cout << "Abriendo video: " << argv[1] << endl;
    } else {
        // Sin argumento: usar la camara del computador
        cap.open(0);
        cout << "Abriendo camara del computador..." << endl;
    }

    // Verificar que se abrio correctamente
    if (!cap.isOpened()) {
        cerr << "Error: No se pudo abrir la fuente de video." << endl;
        cerr << "Uso: ./parte_a [ruta_al_video.mp4]" << endl;
        return -1;
    }

    // ========================================================================
    // Parametros del algoritmo
    // ========================================================================
    int    threshold_val    = 30;    // Umbral de binarizacion (25-50 tipico)
    int    min_contour_area = 1500;  // Area minima de contorno en pixeles
    double learning_rate    = 0.01;  // Tasa de adaptacion del fondo (0 = estatico)

    // Crear instancia del detector
    FrameDifferencer detector(threshold_val, min_contour_area, learning_rate);

    // ========================================================================
    // Capturar el primer cuadro como fondo de referencia
    // ========================================================================
    Mat first_frame;
    cap >> first_frame;

    if (first_frame.empty()) {
        cerr << "Error: No se pudo leer el primer cuadro." << endl;
        return -1;
    }

    // Establecer el primer cuadro como fondo de referencia.
    // Idealmente, este cuadro debe mostrar solo el fondo sin personas.
    detector.setBackground(first_frame);
    cout << "Fondo de referencia establecido." << endl;
    cout << "Resolucion: " << first_frame.cols << "x" << first_frame.rows << endl;
    cout << "Presiona ESC para salir." << endl;

    // ========================================================================
    // Loop principal de procesamiento
    // ========================================================================
    Mat frame;

    while (true) {
        // Leer el siguiente cuadro del video
        cap >> frame;

        // Si el cuadro esta vacio, el video termino
        if (frame.empty()) {
            cout << "Fin del video." << endl;
            break;
        }

        // Paso 1: Procesar el cuadro para obtener la mascara binaria
        // Internamente hace: gris → absdiff → threshold → morfologia
        Mat mask = detector.process(frame);

        // Paso 2: Extraer las regiones de movimiento (bounding boxes)
        // Internamente hace: findContours → filtrar por area → boundingRect
        vector<Rect> regions = detector.getRegions(mask);

        // Paso 3: Dibujar los rectangulos sobre el cuadro original
        for (size_t i = 0; i < regions.size(); i++) {
            // Dibujar rectangulo verde con grosor de 2 pixeles
            rectangle(frame, regions[i], Scalar(0, 255, 0), 2);

            // Etiquetar cada region con su numero
            string label = "Region " + to_string(i + 1);
            putText(frame, label,
                    Point(regions[i].x, regions[i].y - 10),
                    FONT_HERSHEY_SIMPLEX, 0.5,
                    Scalar(0, 255, 0), 1);
        }

        // Mostrar informacion de regiones detectadas en la ventana
        string info = "Detecciones: " + to_string(regions.size());
        putText(frame, info, Point(10, 30),
                FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 255), 2);

        // Paso 4: Mostrar resultados en ventanas
        imshow("Frame Differencing - Original", frame);
        imshow("Frame Differencing - Mascara", mask);

        // Paso 5: Verificar si se presiono ESC (codigo 27) para salir
        int key = waitKey(30);
        if (key == 27) {
            cout << "ESC presionado. Saliendo..." << endl;
            break;
        }
    }

    // ========================================================================
    // Liberar recursos
    // ========================================================================
    cap.release();
    destroyAllWindows();

    return 0;
}