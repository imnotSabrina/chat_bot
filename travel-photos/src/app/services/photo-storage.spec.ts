import { TestBed } from '@angular/core/testing';

import { PhotoStorage } from './photo-storage';

describe('PhotoStorage', () => {
  let service: PhotoStorage;

  beforeEach(() => {
    TestBed.configureTestingModule({});
    service = TestBed.inject(PhotoStorage);
  });

  it('should be created', () => {
    expect(service).toBeTruthy();
  });
});
