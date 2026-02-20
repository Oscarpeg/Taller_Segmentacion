#include "gmm_segmenter.h"
#include <iostream>

using namespace cv;
using namespace std;

// ============================================================================
// Constructor
// ============================================================================
// Inicializa el sustractor de fondo MOG2 y los kernels morfologicos.
//
// MOG2 (Mixture of Gaussians 2) modela cada pixel como una mezcla de K
// distribuciones gaussianas. Cada gaussiana tiene un peso, una media y una
// varianza. Los pixeles que no encajan con ninguna gaussiana dominante del
// modelo se clasifican como primer plano.
//
// Parametros del Config:
//   - history: cuantos cuadros usa para construir/actualizar el modelo (500)
//   - var_threshold: umbral de distancia de Mahalanobis^2 (16.0)
//     Valores menores = mas sensible (detecta mas movimiento)
//     Valores mayores = menos sensible (solo movimiento fuerte)
//   - detect_shadows: si true, las sombras se marcan con valor 127 en la
//     mascara, permitiendo distinguirlas del primer plano real
//   - morph_open_k: tamano del kernel para apertura (eliminar ruido)
//   - morph_close_k: tamano del kernel para cierre (rellenar huecos)
// ============================================================================
GMMSegmenter::GMMSegmenter(const Config& cfg) : cfg_(cfg) {
    // Crear el sustractor de fondo MOG2 con los parametros configurados.
    // Internamente, OpenCV crea K gaussianas por pixel (por defecto K=5)
    // y las actualiza cuadro a cuadro.
    pMOG2_ = createBackgroundSubtractorMOG2(
        cfg_.history,          // Numero de cuadros para el modelo
        cfg_.var_threshold,    // Umbral de Mahalanobis^2
        cfg_.detect_shadows    // Detectar sombras (gris 127)
    );

    // Crear kernels morfologicos de diferente tamano:
    // - Kernel pequeno para apertura: elimina ruido fino
    // - Kernel grande para cierre: une regiones cercanas y rellena huecos
    kernel_open_ = getStructuringElement(
        MORPH_ELLIPSE,
        Size(cfg_.morph_open_k, cfg_.morph_open_k)
    );

    kernel_close_ = getStructuringElement(
        MORPH_ELLIPSE,
        Size(cfg_.morph_close_k, cfg_.morph_close_k)
    );
}

// ============================================================================
// apply
// ============================================================================
// Procesa un cuadro de video y retorna una mascara binaria limpia.
//
// Pipeline:
//   1. pMOG2_->apply(): alimenta el cuadro al modelo GMM.
//      - Actualiza las gaussianas de cada pixel internamente
//      - Produce una mascara con 3 valores posibles:
//        0   = fondo (el pixel encaja con una gaussiana dominante)
//        127 = sombra (si detect_shadows=true)
//        255 = primer plano (no encaja con ninguna gaussiana)
//
//   2. threshold con umbral 200: elimina las sombras (127 < 200 -> negro)
//      Solo quedan los pixeles de primer plano real (255)
//
//   3. MORPH_OPEN: erosion + dilatacion con kernel pequeno
//      Elimina puntos de ruido aislados
//
//   4. MORPH_CLOSE: dilatacion + erosion con kernel grande
//      Rellena huecos y une regiones fragmentadas
//
// Retorna: mascara binaria (CV_8UC1) donde 255 = primer plano
// ============================================================================
Mat GMMSegmenter::apply(const Mat& frame) {
    Mat fg_mask;

    // Paso 1: Aplicar el modelo GMM al cuadro
    // learningRate = -1 indica que OpenCV calcula automaticamente
    // la tasa de aprendizaje basandose en el parametro history.
    // Equivale aproximadamente a lr = 1/history para los primeros cuadros.
    pMOG2_->apply(frame, fg_mask, -1);

    // Paso 2: Eliminar sombras de la mascara
    // MOG2 marca sombras con valor 127. Al aplicar threshold con umbral 200,
    // los pixeles de sombra (127) quedan en negro (0) y solo sobreviven
    // los pixeles de primer plano real (255).
    Mat clean_mask;
    threshold(fg_mask, clean_mask, 200, 255, THRESH_BINARY);

    // Paso 3: Apertura morfologica - eliminar ruido pequeno
    // El kernel pequeno erosiona primero (eliminando puntos blancos sueltos)
    // y luego dilata (restaurando el tamano de las regiones que sobrevivieron).
    morphologyEx(clean_mask, clean_mask, MORPH_OPEN, kernel_open_);

    // Paso 4: Cierre morfologico - rellenar huecos
    // El kernel grande dilata primero (cerrando huecos y uniendo regiones
    // cercanas) y luego erosiona (restaurando los bordes exteriores).
    morphologyEx(clean_mask, clean_mask, MORPH_CLOSE, kernel_close_);

    bitwise_not(clean_mask, clean_mask);

    return clean_mask;
}

// ============================================================================
// getRegions
// ============================================================================
// Extrae bounding boxes de las regiones de primer plano detectadas.
//   1. findContours para detectar bordes de regiones blancas
//   2. Filtrar por area minima para descartar ruido residual
//   3. boundingRect para obtener rectangulos delimitadores
// ============================================================================
vector<Rect> GMMSegmenter::getRegions(const Mat& mask) const {
    vector<Rect> regions;

    // findContours puede modificar la imagen, trabajar sobre una copia
    Mat mask_copy = mask.clone();

    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(mask_copy, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    for (size_t i = 0; i < contours.size(); i++) {
        double area = contourArea(contours[i]);

        // Solo aceptar contornos mas grandes que el area minima configurada
        if (area > cfg_.min_area) {
            Rect bbox = boundingRect(contours[i]);
            regions.push_back(bbox);
        }
    }

   

    return regions;
}

// ============================================================================
// getBackground
// ============================================================================
// Reconstruye la imagen de fondo estimada por el modelo GMM.
//
// Para cada pixel, MOG2 toma la gaussiana con mayor peso (la mas dominante)
// y usa su media como el valor del pixel de fondo.
//
// Util para depuracion y visualizacion: permite ver como el modelo aprende
// y adapta el fondo con el tiempo.
//
// Nota: solo es confiable despues de procesar al menos 'history' cuadros.
// ============================================================================
Mat GMMSegmenter::getBackground() const {
    Mat bg;
    pMOG2_->getBackgroundImage(bg);
    return bg;
}