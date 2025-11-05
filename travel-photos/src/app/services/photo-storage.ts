import { Injectable } from '@angular/core';

export interface TravelPhoto {
  id: string;
  photoUrl: string;
  latitude: number;
  longitude: number;
  timestamp: Date;
  locationName?: string;
}

@Injectable({
  providedIn: 'root'
})
export class PhotoStorageService {
  private readonly STORAGE_KEY = 'travel_photos';

  constructor() { }

  // Salvar foto com localização
  savePhoto(photo: TravelPhoto): void {
    const photos = this.getAllPhotos();
    photos.push(photo);
    localStorage.setItem(this.STORAGE_KEY, JSON.stringify(photos));
  }

  // Obter todas as fotos
  getAllPhotos(): TravelPhoto[] {
    const photosJson = localStorage.getItem(this.STORAGE_KEY);
    if (!photosJson) {
      return [];
    }
    const photos = JSON.parse(photosJson);
    // Converter strings de data de volta para objetos Date
    return photos.map((photo: any) => ({
      ...photo,
      timestamp: new Date(photo.timestamp)
    }));
  }

  // Obter localizações únicas
  getUniqueLocations(): Array<{latitude: number, longitude: number, count: number, photos: TravelPhoto[]}> {
    const photos = this.getAllPhotos();
    const locationMap = new Map<string, TravelPhoto[]>();

    photos.forEach(photo => {
      const key = `${photo.latitude.toFixed(4)},${photo.longitude.toFixed(4)}`;
      if (!locationMap.has(key)) {
        locationMap.set(key, []);
      }
      locationMap.get(key)!.push(photo);
    });

    return Array.from(locationMap.entries()).map(([key, photos]) => {
      const [lat, lng] = key.split(',').map(Number);
      return {
        latitude: lat,
        longitude: lng,
        count: photos.length,
        photos: photos
      };
    });
  }

  // Deletar foto
  deletePhoto(id: string): void {
    const photos = this.getAllPhotos().filter(p => p.id !== id);
    localStorage.setItem(this.STORAGE_KEY, JSON.stringify(photos));
  }

  // Limpar todas as fotos
  clearAll(): void {
    localStorage.removeItem(this.STORAGE_KEY);
  }
}
