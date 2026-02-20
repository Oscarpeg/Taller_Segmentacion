#include "gmm_segmenter.h"
#include <iostream>

using namespace cv;
using namespace std;

int main(int argc, char** argv) {
    // ========================================================================
    // Configurar la fuente de video
    // ========================================================================
    VideoCapture cap;

    if (argc > 1) {
        cap.open(argv[1]);
        cout << "Abriendo video: " << argv[1] << endl;
    } else {
        cap.open(0);
        cout << "Abriendo camara del computador..." << endl;
    }

    if (!cap.isOpened()) {
        cerr << "Error: No se pudo abrir la fuente de video." << endl;
        cerr << "Uso: ./parte_b [ruta_al_video.mp4]" << endl;
        return -1;
    }

    // ========================================================================
    // Configurar parametros del GMM
    // ========================================================================
    // A diferencia de Frame Differencing, GMM no necesita un cuadro de fondo
    // inicial. El modelo se construye automaticamente durante los primeros
    // 'history' cuadros analizando las estadisticas de cada pixel.
    GMMSegmenter::Config cfg;
    cfg.history        = 500;   // Cuadros para construir el modelo de fondo
    cfg.var_threshold  = 16.0;  // Sensibilidad (menor = mas sensible)
    cfg.detect_shadows = true;  // Detectar y marcar sombras
    cfg.min_area       = 1500;  // Area minima de contorno valido
    cfg.morph_open_k   = 3;     // Kernel de apertura (eliminar ruido)
    cfg.morph_close_k  = 7;     // Kernel de cierre (rellenar huecos)

    GMMSegmenter segmenter(cfg);

    // Leer primer cuadro para obtener la resolucion
    Mat frame;
    cap >> frame;
    if (frame.empty()) {
        cerr << "Error: No se pudo leer el primer cuadro." << endl;
        return -1;
    }

    cout << "Resolucion: " << frame.cols << "x" << frame.rows << endl;
    cout << "Parametros GMM:" << endl;
    cout << "  History:        " << cfg.history << endl;
    cout << "  Var Threshold:  " << cfg.var_threshold << endl;
    cout << "  Detect Shadows: " << (cfg.detect_shadows ? "true" : "false") << endl;
    cout << "  Min Area:       " << cfg.min_area << endl;
    cout << "Presiona ESC para salir." << endl;

    // ========================================================================
    // Loop principal de procesamiento
    // ========================================================================
    int frame_count = 0;

    while (true) {
        // En la primera iteracion ya tenemos el frame leido arriba;
        // en las siguientes, leemos uno nuevo
        if (frame_count > 0) {
            cap >> frame;
            if (frame.empty()) {
                cout << "Fin del video." << endl;
                break;
            }
        }
        frame_count++;

        // Paso 1: Aplicar el modelo GMM para obtener la mascara binaria
        // Internamente: MOG2->apply → threshold (quitar sombras) → morfologia
        Mat mask = segmenter.apply(frame);

        // Paso 2: Extraer regiones de movimiento (bounding boxes)
        vector<Rect> regions = segmenter.getRegions(mask);

        // Paso 3: Dibujar los rectangulos sobre el cuadro original
        Mat display = frame.clone();

        for (size_t i = 0; i < regions.size(); i++) {
            // Rectangulo verde con grosor de 2 pixeles
            rectangle(display, regions[i], Scalar(0, 255, 0), 2);

            // Etiqueta con numero de region
            string label = "Region " + to_string(i + 1);
            putText(display, label,
                    Point(regions[i].x, regions[i].y - 10),
                    FONT_HERSHEY_SIMPLEX, 0.5,
                    Scalar(0, 255, 0), 1);
        }

        // Mostrar informacion en pantalla
        string info = "Detecciones: " + to_string(regions.size())
                     + " | Frame: " + to_string(frame_count);
        putText(display, info, Point(10, 30),
                FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 255), 2);

        // Paso 4: Mostrar las 3 ventanas de salida
        imshow("GMM - Original con Detecciones", display);
        imshow("GMM - Mascara Primer Plano", mask);

        // Mostrar el fondo estimado por el modelo
        // Solo disponible despues de suficientes cuadros procesados
        Mat bg = segmenter.getBackground();
        if (!bg.empty()) {
            imshow("GMM - Fondo Estimado", bg);
        }

        // Paso 5: Verificar tecla ESC para salir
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