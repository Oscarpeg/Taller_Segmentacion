#include "frame_diff.h"
#include <iostream>

using namespace cv;
using namespace std;

// ============================================================================
// Constructor
// ============================================================================
// Inicializa los parametros del algoritmo y crea el kernel morfologico.
// - threshold_val: umbral para binarizar la diferencia (tipicamente 25-50)
// - min_contour_area: area minima en pixeles para considerar un contorno valido
// - learning_rate: tasa de actualizacion del fondo (0 = estatico, >0 = adaptativo)
// ============================================================================
FrameDifferencer::FrameDifferencer(int threshold_val, int min_contour_area,
                                   double learning_rate)
    : threshold_val_(threshold_val),
      min_area_(min_contour_area),
      learning_rate_(learning_rate)
{
    // Crear kernel eliptico de 5x5 para operaciones morfologicas.
    // La forma eliptica produce bordes mas suaves que un kernel rectangular.
    kernel_ = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
}

// ============================================================================
// setBackground
// ============================================================================
// Captura el cuadro de referencia (fondo) contra el cual se comparan los
// cuadros siguientes. Se convierte a escala de grises porque la diferencia
// de intensidad es suficiente para detectar movimiento y reduce el costo
// computacional de 3 canales a 1.
// ============================================================================
void FrameDifferencer::setBackground(const Mat& frame) {
    // Convertir el cuadro BGR a escala de grises y almacenarlo
    cvtColor(frame, background_, COLOR_BGR2GRAY);
}

// ============================================================================
// process
// ============================================================================
// Pipeline principal de deteccion de movimiento:
//   1. Convertir cuadro actual a escala de grises
//   2. Calcular diferencia absoluta con el fondo: |fondo - actual|
//   3. Binarizar: si la diferencia > umbral → blanco (movimiento), sino → negro
//   4. Limpiar la mascara con operaciones morfologicas:
//      - MORPH_OPEN  (erosion + dilatacion): elimina puntos de ruido pequenos
//      - MORPH_CLOSE (dilatacion + erosion): rellena huecos dentro de regiones
//   5. Actualizar el fondo si learning_rate > 0
//
// Retorna: mascara binaria (CV_8UC1) donde blanco = primer plano
// ============================================================================
Mat FrameDifferencer::process(const Mat& frame) {
    // Paso 1: Convertir cuadro actual a escala de grises
    Mat current_gray;
    cvtColor(frame, current_gray, COLOR_BGR2GRAY);

    // Paso 2: Diferencia absoluta pixel a pixel con el fondo
    // dst(x,y) = |background_(x,y) - current_gray(x,y)|
    // Donde hay movimiento, la diferencia sera grande;
    // donde no hay cambio, sera cercana a 0.
    Mat diff;
    absdiff(background_, current_gray, diff);

    // Paso 3: Binarizar la diferencia
    // Si diff(x,y) > threshold_val_ → mask(x,y) = 255 (primer plano)
    // Si diff(x,y) <= threshold_val_ → mask(x,y) = 0   (fondo)
    Mat mask;
    threshold(diff, mask, threshold_val_, 255, THRESH_BINARY);

    // Paso 4a: Apertura morfologica (MORPH_OPEN = erosion + dilatacion)
    // Elimina regiones blancas pequenas (ruido) que no corresponden
    // a movimiento real sino a fluctuaciones de la camara o iluminacion.
    morphologyEx(mask, mask, MORPH_OPEN, kernel_);

    // Paso 4b: Cierre morfologico (MORPH_CLOSE = dilatacion + erosion)
    // Rellena huecos negros dentro de regiones blancas grandes,
    // unificando la silueta de la persona detectada.
    morphologyEx(mask, mask, MORPH_CLOSE, kernel_);

    // Paso 5: Actualizar el fondo adaptativamente (si aplica)
    updateBackground(frame);

    bitwise_not(mask, mask);

    return mask;
}

// ============================================================================
// getRegions
// ============================================================================
// Extrae rectangulos delimitadores (bounding boxes) de las regiones de
// movimiento detectadas en la mascara binaria.
//
// Pipeline:
//   1. findContours: detecta los bordes de cada region blanca
//   2. Filtrar por area minima: descarta regiones demasiado pequenas
//   3. boundingRect: calcula el rectangulo que encierra cada contorno
//
// Parametros:
//   - mask: mascara binaria resultado de process()
// Retorna: vector de cv::Rect con las regiones validas
// ============================================================================
vector<Rect> FrameDifferencer::getRegions(const Mat& mask) {
    vector<Rect> regions;

    // Encontrar contornos en la mascara binaria
    // RETR_EXTERNAL: solo contornos exteriores (ignora huecos internos)
    // CHAIN_APPROX_SIMPLE: comprime segmentos horizontales/verticales/diagonales
    //                       guardando solo los puntos extremos (ahorra memoria)
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(mask, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    // Recorrer cada contorno encontrado
    for (size_t i = 0; i < contours.size(); i++) {
        // Calcular el area del contorno en pixeles
        double area = contourArea(contours[i]);

        // Filtrar: solo aceptar contornos con area mayor al minimo configurado.
        // Esto descarta ruido residual que paso las operaciones morfologicas.
        if (area > min_area_) {
            // Calcular el rectangulo alineado con los ejes que encierra el contorno
            Rect bbox = boundingRect(contours[i]);
            regions.push_back(bbox);
        }
    }

    return regions;
}

// ============================================================================
// updateBackground
// ============================================================================
// Actualiza el modelo de fondo usando una combinacion lineal ponderada:
//   nuevo_fondo = (1 - learning_rate) * fondo_actual + learning_rate * cuadro_actual
//
// Si learning_rate_ == 0: el fondo nunca cambia (estatico).
// Si learning_rate_ > 0 (ej: 0.01): el fondo se adapta lentamente a cambios
//   graduales de iluminacion, evitando falsos positivos a largo plazo.
//
// Nota: un learning_rate muy alto haria que objetos quietos se "absorban"
// en el fondo demasiado rapido.
// ============================================================================
void FrameDifferencer::updateBackground(const Mat& frame) {
    // Solo actualizar si el learning rate es mayor que 0
    if (learning_rate_ > 0.0) {
        Mat current_gray;
        cvtColor(frame, current_gray, COLOR_BGR2GRAY);

        // addWeighted realiza: dst = alpha*src1 + beta*src2 + gamma
        // Aqui: background_ = (1 - lr) * background_ + lr * current_gray + 0
        addWeighted(background_, 1.0 - learning_rate_,
                    current_gray, learning_rate_,
                    0.0, background_);
    }
}